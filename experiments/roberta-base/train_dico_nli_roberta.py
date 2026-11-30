"""RoBERTa-base DiCo-NLI: independent cross-entropy and reversal-aware experiments.

Run from experiments/roberta-base; use --mode standard or --mode reversal.
Both modes train fresh models and save independent results. See README.md.
"""
import argparse
import json
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

from metrics import LABELS, L2I, I2L, REV, score_predictions

MODEL = 'FacebookAI/roberta-base'  # ~125M parameters; no 'RoBERTa-v3' model family


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_csv(path, name):
    df = pd.read_csv(path)
    needed = {'instance_id', 'pair_id', 'text1', 'text2', 'label'}
    if not needed.issubset(df.columns):
        raise ValueError(f'{name}: missing columns {sorted(needed - set(df.columns))}')
    if df[list(needed)].isna().any().any() or df.instance_id.duplicated().any():
        raise ValueError(f'{name}: missing values or duplicate instance IDs')
    if not set(df.label).issubset(L2I):
        raise ValueError(f'{name}: unknown labels {set(df.label) - set(L2I)}')
    df['labels'] = df.label.map(L2I).astype(int)
    return df


def validate_pairs(df):
    for pid, group in df.groupby('pair_id', sort=False):
        if len(group) == 1 and group.iloc[0].label == 'NEGATIVE_OTHER':
            continue
        if len(group) != 2:
            raise ValueError(f'{pid}: expected 2 rows for reversible pair')
        a, b = group.iloc[0], group.iloc[1]
        if a.text1 != b.text2 or a.text2 != b.text1 or REV[int(a.labels)] != int(b.labels):
            raise ValueError(f'{pid}: inconsistent pair')
        if a.label == 'NEGATIVE_OTHER':
            raise ValueError(f'{pid}: negative pair unexpectedly duplicated; inspect task data')




class Items(Dataset):
    def __init__(self, df, tokenizer, max_length):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        x = self.tokenizer(r.text1, r.text2, truncation=True, max_length=self.max_length)
        x['labels'] = int(r.labels)
        return x


class Pairs(Dataset):
    def __init__(self, df, tokenizer, max_length):
        self.rows = []
        self.tokenizer = tokenizer
        self.max_length = max_length
        for _, g in df.groupby('pair_id', sort=False):
            original = g[g.instance_id.astype(str).str.endswith('__original')]
            r = original.iloc[0] if len(original) else g.iloc[0]
            self.rows.append((r.text1, r.text2, int(r.labels)))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        a, b, label = self.rows[i]
        return {'a': self.tokenizer(a, b, truncation=True, max_length=self.max_length),
                'b': self.tokenizer(b, a, truncation=True, max_length=self.max_length),
                'ya': label, 'yb': REV[label]}


def pair_collate(tokenizer):
    pad = DataCollatorWithPadding(tokenizer)
    def fn(items):
        return {'a': pad([x['a'] for x in items]), 'b': pad([x['b'] for x in items]),
                'ya': torch.tensor([x['ya'] for x in items]),
                'yb': torch.tensor([x['yb'] for x in items])}
    return fn


def amp_context(device):
    return torch.autocast('cuda', dtype=torch.float16) if device.type == 'cuda' else nullcontext()


def predict(model, loader, device):
    model.eval()
    predictions, confidences, losses = [], [], []
    with torch.inference_mode():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with amp_context(device):
                logits = model(**batch).logits
            probs = logits.float().softmax(-1)
            predictions.extend(probs.argmax(-1).cpu().tolist())
            confidences.extend(probs.max(-1).values.cpu().tolist())
            losses.append(float(F.cross_entropy(logits.float(), batch['labels']).item()) * len(batch['labels']))
    return predictions, confidences, sum(losses) / len(predictions)


def evaluate(model, loader, df, device):
    ids, conf, loss = predict(model, loader, device)
    p = pd.DataFrame({'instance_id': df.instance_id.to_list(), 'label': [I2L[i] for i in ids]})
    metrics, errors = score_predictions(df, p)
    metrics['dev_loss'] = loss
    return metrics, errors, p.assign(confidence=conf)


def loss_for_batch(model, batch, mode, device, weight):
    if mode == 'standard':
        # EXPERIMENT 1: classification cross-entropy only, no consistency term.
        x = {k: v.to(device) for k, v in batch.items()}
        loss = model(**x).loss
        return loss, loss, loss.new_zeros(()), len(x['labels'])
    # EXPERIMENT 2: same shared RoBERTa weights used on (A,B) and (B,A).
    # Two CE losses are averaged, then weighted consistency MSE is added.
    a = {k: v.to(device) for k, v in batch['a'].items()}
    b = {k: v.to(device) for k, v in batch['b'].items()}
    la, lb = model(**a).logits, model(**b).logits
    cls = (F.cross_entropy(la.float(), batch['ya'].to(device)) + F.cross_entropy(lb.float(), batch['yb'].to(device))) / 2
    # Reorder flipped probabilities: FORWARD <-> BACKWARD.
    # NEGATIVE_OTHER participates in this training loss but is excluded from
    # official SoftCons/HardCons evaluation, which use reversible gold pairs.
    consistency = F.mse_loss(la.float().softmax(-1), lb.float().softmax(-1)[:, REV])
    return cls + weight * consistency, cls, consistency, len(batch['ya'])


def save_training_state(path, model, optimizer, scaler, epoch, best_f1, best_epoch, stale, history, args):
    """Epoch-boundary checkpoint: not an exact mid-epoch restart."""
    path.mkdir(parents=True, exist_ok=True)
    state = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
             'scaler': scaler.state_dict(), 'epoch': epoch, 'best_f1': best_f1,
             'best_epoch': best_epoch, 'stale': stale, 'history': history,
             'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
             'torch_rng': torch.get_rng_state(), 'config': vars(args)}
    if torch.cuda.is_available():
        state['cuda_rng'] = torch.cuda.get_rng_state_all()
    tmp = path / 'state.tmp'
    torch.save(state, tmp)
    tmp.replace(path / 'state.pt')


def run(args, train_df, dev_df, device):
    out = args.output_dir / args.mode
    if not args.resume and (out / 'last_checkpoint' / 'state.pt').exists():
        raise FileExistsError(
            f'Existing run in {out}. Use --resume, or choose a new --output-dir.'
        )
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, use_fast=True)
    dev_loader = DataLoader(Items(dev_df, tokenizer, args.max_length), batch_size=args.eval_batch_size,
                            collate_fn=DataCollatorWithPadding(tokenizer))
    if args.mode == 'standard':
        dataset = Items(train_df, tokenizer, args.max_length)
        collate = DataCollatorWithPadding(tokenizer)
        batch_size = args.batch_size
    else:
        dataset = Pairs(train_df, tokenizer, args.max_length)
        collate = pair_collate(tokenizer)
        batch_size = args.reverse_batch_size
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, num_labels=4, id2label=I2L, label2id=L2I).to(device)
    if device.type == 'cuda':
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    start, best_f1, best_epoch, stale, history = 1, -1., 0, 0, []
    if args.resume:
        state_file = out / 'last_checkpoint' / 'state.pt'
        if not state_file.exists():
            raise FileNotFoundError(f'No checkpoint to resume: {state_file}')
        state = torch.load(state_file, map_location='cpu', weights_only=False)
        previous = state['config']
        keys = ('mode', 'max_length', 'batch_size', 'reverse_batch_size', 'grad_accum', 'learning_rate', 'consistency_weight', 'seed', 'train_csv', 'dev_csv')
        if any(previous[k] != getattr(args, k) for k in keys):
            raise ValueError('Resume configuration differs from saved checkpoint')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        random.setstate(state['python_rng'])
        np.random.set_state(state['numpy_rng'])
        torch.set_rng_state(state['torch_rng'])
        if device.type == 'cuda' and 'cuda_rng' in state:
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        start, best_f1, best_epoch, stale, history = state['epoch'] + 1, state['best_f1'], state['best_epoch'], state['stale'], state['history']
        print(f'Resumed at epoch {start}; best epoch {best_epoch}')
    for epoch in range(start, args.epochs + 1):
        # Epoch-specific seed keeps batch order deterministic across epoch-boundary resume.
        generator = torch.Generator().manual_seed(args.seed + epoch)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator, collate_fn=collate)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        totals = np.zeros(3)
        count = 0
        for i, batch in enumerate(tqdm(loader, desc=f'{args.mode} epoch {epoch}/{args.epochs}'), 1):
            with amp_context(device):
                loss, cls, cons, n = loss_for_batch(model, batch, args.mode, device, args.consistency_weight)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss at epoch {epoch} batch {i}')
            remaining = len(loader) - ((i - 1) // args.grad_accum) * args.grad_accum
            divisor = min(args.grad_accum, remaining)
            scaler.scale(loss / divisor).backward()
            if i % args.grad_accum == 0 or i == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            totals += np.array([loss.detach().item(), cls.detach().item(), cons.detach().item()]) * n
            count += n
        metrics, errors, predictions = evaluate(model, dev_loader, dev_df, device)
        row = {'epoch': epoch, 'train_total_loss': totals[0] / count,
               'train_classification_loss': totals[1] / count,
               'train_consistency_loss': totals[2] / count, **metrics}
        history.append(row)
        print(json.dumps(row, indent=2))
        improved = metrics['weighted_f1'] > best_f1 + args.min_delta
        if improved:
            best_f1, best_epoch, stale = metrics['weighted_f1'], epoch, 0
            model.save_pretrained(out / 'best_model', safe_serialization=True)
            tokenizer.save_pretrained(out / 'best_model')
            predictions[['instance_id', 'label']].to_csv(out / 'official_predictions.csv', index=False)
            predictions.rename(columns={'label': 'predicted_label'}).to_csv(out / 'dev_predictions_detailed.csv', index=False)
            (out / 'pair_errors.json').write_text(json.dumps(errors, indent=2))
            (out / 'metrics.json').write_text(json.dumps({'model': MODEL, 'mode': args.mode, 'best_epoch': epoch, **metrics}, indent=2))
            (out / 'classification_report.txt').write_text(classification_report(dev_df.label, predictions.label, labels=LABELS, zero_division=0))
            pd.DataFrame(confusion_matrix(dev_df.label, predictions.label, labels=LABELS), index=LABELS, columns=LABELS).to_csv(out / 'confusion_matrix.csv')
        else:
            stale += 1
        pd.DataFrame(history).to_csv(out / 'training_history.csv', index=False)
        # Write epoch-level dataframe to CSV even if Colab disconnects later.
        pd.DataFrame(history).to_csv(out / 'epoch_metrics_df.csv', index=False)
        save_training_state(out / 'last_checkpoint', model, optimizer, scaler, epoch, best_f1, best_epoch, stale, history, args)
        if stale >= args.patience:
            print(f'Early stopping after epoch {epoch}; best epoch {best_epoch}')
            break
    print('Finished. Best epoch:', best_epoch, 'Best weighted F1:', best_f1)
    print('Outputs:', out.resolve())



def write_comparison(output_dir):
    """Save one row per finished experiment and a joint summary CSV.

    These are checkpoint-selected development scores, not test-set scores.
    All three official primary metrics remain separate columns.
    """
    frames = []
    for mode in ('standard', 'reversal'):
        metrics_file = output_dir / mode / 'metrics.json'
        if metrics_file.exists():
            data = json.loads(metrics_file.read_text())
            selected = {key: data.get(key) for key in (
                'model', 'mode', 'best_epoch', 'weighted_f1', 'soft_cons',
                'hard_cons', 'macro_f1', 'accuracy', 'reversible_pairs',
                'total_items')}
            frame = pd.DataFrame([selected])
            frame.to_csv(output_dir / mode / 'results_df.csv', index=False)
            frames.append(frame)
    if frames:
        comparison = pd.concat(frames, ignore_index=True)
        comparison.to_csv(output_dir / 'comparison_df.csv', index=False)
        print('Saved comparison to', output_dir / 'comparison_df.csv')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-csv', type=Path, default=Path('data/dico_nli_train_track1_participant_labeled.csv'))
    p.add_argument('--dev-csv', type=Path, default=Path('data/dico_nli_dev_track1_participant_labeled.csv'))
    p.add_argument('--output-dir', type=Path, default=Path('outputs'))
    p.add_argument('--mode', choices=['validate', 'standard', 'reversal', 'both'], default='validate')
    p.add_argument('--device', choices=['auto', 'cuda', 'cpu', 'mps'], default='auto')
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--reverse-batch-size', type=int, default=1)
    p.add_argument('--eval-batch-size', type=int, default=2)
    p.add_argument('--max-length', type=int, default=128)
    p.add_argument('--learning-rate', type=float, default=2e-5)
    p.add_argument('--consistency-weight', type=float, default=0.5)
    p.add_argument('--grad-accum', type=int, default=4)
    p.add_argument('--patience', type=int, default=2)
    p.add_argument('--min-delta', type=float, default=0.001)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--resume', action='store_true', help='Resume at next epoch from last_checkpoint/state.pt')
    args = p.parse_args()
    if args.grad_accum < 1 or args.patience < 1 or args.epochs < 1:
        p.error('grad-accum, patience and epochs must be positive')
    seed_all(args.seed)
    train_df, dev_df = load_csv(args.train_csv, 'train'), load_csv(args.dev_csv, 'dev')
    if set(train_df.pair_id) & set(dev_df.pair_id):
        raise ValueError('Train/dev pair_id leakage detected')
    validate_pairs(train_df)
    validate_pairs(dev_df)
    print(f'Data valid: train {len(train_df)} rows/{train_df.pair_id.nunique()} pairs; dev {len(dev_df)} rows/{dev_df.pair_id.nunique()} pairs')
    if args.mode == 'validate':
        return
    if args.mode == 'both' and args.resume:
        p.error('For safe recovery, resume a single experiment with --mode standard or --mode reversal')
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu') if args.device == 'auto' else torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA not available')
    print('Device:', device, 'Model:', MODEL)
    if args.mode == 'both':
        # Two independently initialized models, each with its own saved artifacts.
        for mode in ('standard', 'reversal'):
            args.mode = mode
            print(f'\n=== Running independent {mode} experiment ===')
            seed_all(args.seed)
            run(args, train_df, dev_df, device)
        args.mode = 'both'
        write_comparison(args.output_dir)
    else:
        run(args, train_df, dev_df, device)
        write_comparison(args.output_dir)


if __name__ == '__main__':
    main()
