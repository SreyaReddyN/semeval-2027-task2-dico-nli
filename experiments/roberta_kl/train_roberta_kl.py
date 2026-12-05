"""DiCo-NLI RoBERTa-base: paired CE with optional symmetric-KL regularization.

Run from experiments/roberta_kl. Default supervision reproduces the paired CE objective.
"""
import argparse
import hashlib
import tempfile
import json
import math
import random
import subprocess
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from metrics import LABELS, L2I, I2L, REV, score_predictions

from official_outputs import DETAIL_COLUMNS, dump_json, report_tables, score_official, write_predictions

MODEL = 'FacebookAI/roberta-base'


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_data(path, name):
    df = pd.read_csv(path, dtype={'instance_id': str, 'pair_id': str})
    needed = {'instance_id', 'pair_id', 'text1', 'text2', 'label'}
    if not needed.issubset(df.columns):
        raise ValueError(f'{name}: missing {sorted(needed - set(df.columns))}')
    if (df.empty or df[list(needed)].isna().any().any() or df.instance_id.duplicated().any()
            or any(df[key].astype(str).str.strip().eq('').any() for key in needed)):
        raise ValueError(f'{name}: missing fields or duplicate instance_id')
    if not set(df['label']).issubset(L2I):
        raise ValueError(f'{name}: invalid labels')
    df['labels'] = df['label'].map(L2I).astype(int)
    validate_pairs(df)
    return df


def validate_pairs(df):
    for pid, group in df.groupby('pair_id', sort=False):
        if len(group) == 1 and group.iloc[0].label == 'NEGATIVE_OTHER':
            continue
        if len(group) != 2 or 'NEGATIVE_OTHER' in set(group.label):
            raise ValueError(f'{pid}: invalid group size/label')
        a, b = group.iloc[0], group.iloc[1]
        if a.text1 != b.text2 or a.text2 != b.text1 or REV[int(a.labels)] != int(b.labels):
            raise ValueError(f'{pid}: inconsistent directional pair')


class OrderedItems(Dataset):
    """Development set: preserve original row order for official predictions."""
    def __init__(self, df, tok, max_length):
        self.df, self.tok, self.max_length = df.reset_index(drop=True), tok, max_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        obj = self.tok(row.text1, row.text2, max_length=self.max_length, truncation=True)
        obj['labels'] = int(row.labels)
        return obj


class PairDataset(Dataset):
    """One unit per pair_id: both directions of positive pairs, one NEGATIVE_OTHER singleton.

    Negatives receive a single CE loss; never invent a second labeled example.
    Symmetric KL is applied ONLY to known reversible training pairs.
    """
    def __init__(self, df, tok, max_length):
        self.examples = []
        self.tok, self.max_length = tok, max_length
        for _, g in df.groupby('pair_id', sort=False):
            original = g[g.instance_id.astype(str).str.endswith('__original')]
            row = original.iloc[0] if len(original) else g.iloc[0]
            self.examples.append((row.text1, row.text2, int(row.labels), len(g) == 2))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        a, b, label, reversible = self.examples[i]
        x = self.tok(a, b, truncation=True, max_length=self.max_length)
        y = self.tok(b, a, truncation=True, max_length=self.max_length) if reversible else None
        return {'a': x, 'b': y, 'ya': label, 'yb': REV[label] if reversible else -1,
                'reversible': reversible}


def collator(tok):
    from transformers import DataCollatorWithPadding
    pad = DataCollatorWithPadding(tok)
    def collate(items):
        positive = [item for item in items if item['reversible']]
        return {
            'a': pad([item['a'] for item in items]),
            'b': pad([item['b'] for item in positive]) if positive else None,
            'ya': torch.tensor([item['ya'] for item in items], dtype=torch.long),
            'yb': torch.tensor([item['yb'] for item in positive], dtype=torch.long),
            'pos_indices': torch.tensor([i for i, item in enumerate(items) if item['reversible']], dtype=torch.long),
        }
    return collate


def symmetric_kl(logits_a, logits_b_aligned):
    """Mean over examples of 0.5*(KL(P||Q)+KL(Q||P)); logits already aligned."""
    log_p = F.log_softmax(logits_a.float(), dim=-1)
    log_q = F.log_softmax(logits_b_aligned.float(), dim=-1)
    return 0.5 * (
        F.kl_div(log_p, log_q, reduction='batchmean', log_target=True)
        + F.kl_div(log_q, log_p, reduction='batchmean', log_target=True)
    )


def pair_average(primary, reverse, indices):
    if reverse is not None:
        indices = indices.to(primary.device)
        primary = primary.index_copy(0, indices, (primary[indices] + reverse) / 2)
    return primary.mean()


def paired_consistency(logits_a, logits_b, indices, weight, kind):
    if logits_b is None or weight == 0:
        return logits_a.new_zeros((), dtype=torch.float32)
    original = logits_a[indices.to(logits_a.device)].float()
    aligned = logits_b.float()[:, REV]
    if kind == 'kl':
        return symmetric_kl(original, aligned)
    if kind == 'mse':
        return F.mse_loss(original.softmax(-1), aligned.softmax(-1))
    raise ValueError('Unknown consistency loss')


def calculate_loss(logits_a, logits_b, labels_a, labels_b, pos_indices,
                   class_weights, kl_weight, consistency_kind='kl'):
    """Average reversible directions within each source pair and retain singletons."""
    primary = F.cross_entropy(logits_a.float(), labels_a.to(logits_a.device),
                              weight=class_weights, reduction='none')
    reverse = (F.cross_entropy(logits_b.float(), labels_b.to(logits_a.device),
                              weight=class_weights, reduction='none')
               if logits_b is not None else None)
    cls = pair_average(primary, reverse, pos_indices)
    consistency = paired_consistency(logits_a, logits_b, pos_indices, kl_weight, consistency_kind)
    return cls + kl_weight * consistency, cls, consistency


def amp_context(device):
    return torch.autocast('cuda', dtype=torch.float16) if device.type == 'cuda' else nullcontext()


@torch.no_grad()
def evaluate(model, df, tok, device, batch_size, max_length, organizer=None, reference=None):
    from transformers import DataCollatorWithPadding
    loader = DataLoader(OrderedItems(df, tok, max_length), batch_size=batch_size,
                        collate_fn=DataCollatorWithPadding(tok))
    model.eval()
    ids, probs_all, loss_total = [], [], 0.0
    for batch in loader:
        x = {k: v.to(device) for k, v in batch.items()}
        with amp_context(device):
            logits = model(**{key: value for key, value in x.items() if key != 'labels'}).logits.float()
        probs = logits.softmax(-1)
        ids.extend(probs.argmax(-1).cpu().tolist())
        probs_all.extend(probs.cpu().tolist())
        loss_total += F.cross_entropy(logits, x['labels'], reduction='sum').item()
    preds = pd.DataFrame({'instance_id': df.instance_id.tolist(),
                          'label': [I2L[i] for i in ids]})
    scores, errors = score_predictions(df, preds)
    if organizer:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'predictions.csv'
            preds.to_csv(path, index=False)
            scores, official = score_official(organizer, reference, path)
        errors = official['consistency']['pair_errors']
    scores['dev_loss'] = loss_total / len(df)
    detailed = preds.rename(columns={'label': 'predicted_label'}).copy()
    array = np.asarray(probs_all)
    for idx, label in enumerate(LABELS):
        detailed[f'prob_{label.lower()}'] = array[:, idx]
    detailed['confidence'] = array.max(axis=1)
    return scores, errors, preds, detailed


def args_for_resume(args):
    keys = ('model', 'train_csv', 'dev_csv', 'max_length', 'batch_size', 'grad_accum',
            'learning_rate', 'weight_decay', 'warmup_ratio', 'kl_weight', 'negative_weight',
            'classifier_dropout', 'seed', 'epochs', 'max_train_batches', 'consistency_kind')
    config = {k: str(getattr(args, k)) for k in keys}
    options = {'classifier_type': 'standard', 'hierarchical_weight': 1., 'focal_gamma': 0.,
               'label_smoothing': 0., 'organizer': None, 'dev_reference': None,
               'exclude_overlaps': False}
    config.update({key: str(value) for key, default in options.items()
                   if (value := getattr(args, key, default)) != default})
    return config


def save_state(out, model, optimizer, scheduler, scaler, args, epoch, best_epoch,
               best_f1, stale, history):
    state = {
        'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(),
        'epoch': epoch, 'best_epoch': best_epoch, 'best_f1': best_f1,
        'stale': stale, 'history': history, 'config': args_for_resume(args),
        'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
        'torch_rng': torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state['cuda_rng'] = torch.cuda.get_rng_state_all()
    destination = out / 'last_checkpoint'
    destination.mkdir(exist_ok=True, parents=True)
    tmp = destination / 'state.tmp'
    torch.save(state, tmp)
    tmp.replace(destination / 'state.pt')


def train(args, train_df, dev_df, device):
    from transformers import (AutoConfig,
                              AutoTokenizer, get_linear_schedule_with_warmup)
    from negative_objectives import item_objective, load_classifier
    out = args.output_dir
    if not args.resume and out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Results already exist at {out}. Use --resume or new --output-dir.')
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    dataset = PairDataset(train_df, tok, args.max_length)
    batch_collate = collator(tok)
    if args.max_train_batches:
        print('SMOKE TEST: limited training batches; metrics are NOT comparable to full training.')
    batches_per_epoch = math.ceil(len(dataset) / args.batch_size)
    batches_per_epoch = min(batches_per_epoch, args.max_train_batches) if args.max_train_batches else batches_per_epoch
    steps_per_epoch = math.ceil(batches_per_epoch / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    config = AutoConfig.from_pretrained(args.model, num_labels=4,
                                         id2label=I2L, label2id=L2I)
    config.classifier_dropout = args.classifier_dropout
    config.dico_classifier_type = args.classifier_type
    config.dico_max_length = args.max_length
    model = load_classifier(
        args.model, config=config, ignore_mismatched_sizes=True).to(device)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={'use_reentrant': False})
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                   weight_decay=args.weight_decay)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    fingerprints = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in (args.train_csv, args.dev_csv, args.dev_reference) if path}
    config_path = out / 'training_config.json'
    if args.resume and config_path.exists():
        if json.loads(config_path.read_text())['sha256'] != fingerprints:
            raise ValueError('Input contents changed since the recorded training run')
    weights = torch.tensor([1., 1., 1., args.negative_weight], device=device)
    start, best_f1, best_epoch, stale, history = 1, float('-inf'), 0, 0, []
    if args.resume:
        path = out / 'last_checkpoint/state.pt'
        if not path.exists():
            raise FileNotFoundError(f'Checkpoint missing: {path}')
        state = torch.load(path, map_location='cpu', weights_only=False)
        if state['config'] != args_for_resume(args):
            raise ValueError('Resume arguments differ: use EXACT same hyperparameters/epochs/paths')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler'])
        random.setstate(state['python_rng'])
        np.random.set_state(state['numpy_rng'])
        torch.set_rng_state(state['torch_rng'])
        if device.type == 'cuda' and 'cuda_rng' in state:
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        start, best_f1, best_epoch, stale, history = (
            state['epoch'] + 1, state['best_f1'], state['best_epoch'],
            state['stale'], state['history'])
        print(f'Resuming from epoch {start}; current best epoch {best_epoch}')

    root = Path(__file__).resolve().parents[2]
    marker = root / 'SOURCE_REVISION'
    git = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'],
                         capture_output=True, text=True)
    revision = marker.read_text().strip() if marker.is_file() else git.stdout.strip() or None
    dump_json(config_path, {'arguments': vars(args), 'sha256': fingerprints, 'revision': revision,
                            'selection': 'weighted_f1 with min_delta; ties keep earlier epoch',
                            'evaluation': 'organizer' if args.organizer else 'legacy local scorer'})

    for epoch in range(start, args.epochs + 1):
        gen = torch.Generator().manual_seed(args.seed + epoch)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                            generator=gen, collate_fn=batch_collate, num_workers=0)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total = np.zeros(3, dtype=np.float64)
        num_examples = 0
        pbar = tqdm(loader, desc=f'KL experiment epoch {epoch}/{args.epochs}')
        for index, batch in enumerate(pbar, 1):
            if args.max_train_batches and index > args.max_train_batches:
                break
            xa = {k: v.to(device) for k, v in batch['a'].items()}
            xb = {k: v.to(device) for k, v in batch['b'].items()} if batch['b'] is not None else None
            with amp_context(device):
                output_a = model(**xa)
                output_b = model(**xb) if xb is not None else None
                logit_b = output_b.logits if output_b is not None else None
                if args.classifier_type == 'hierarchical' or args.focal_gamma or args.label_smoothing:
                    options = (weights, args.focal_gamma, args.label_smoothing,
                               args.hierarchical_weight)
                    primary = item_objective(output_a, batch['ya'], *options)
                    reverse = (item_objective(output_b, batch['yb'], *options)
                               if output_b is not None else None)
                    cls = pair_average(primary, reverse, batch['pos_indices'])
                    cons = paired_consistency(output_a.logits, logit_b, batch['pos_indices'],
                                              args.kl_weight, args.consistency_kind)
                    loss = cls + args.kl_weight * cons
                else:
                    loss, cls, cons = calculate_loss(
                        output_a.logits, logit_b, batch['ya'], batch['yb'], batch['pos_indices'],
                        weights, args.kl_weight, args.consistency_kind)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss in epoch {epoch}, batch {index}')
            remaining = batches_per_epoch - ((index - 1) // args.grad_accum) * args.grad_accum
            divisor = min(args.grad_accum, remaining)
            scaler.scale(loss / divisor).backward()
            if index % args.grad_accum == 0 or index == batches_per_epoch:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= previous_scale:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            n = len(batch['ya'])
            total += np.array([loss.detach().item(), cls.detach().item(), cons.detach().item()]) * n
            num_examples += n
        scores, errors, preds, detailed = evaluate(
            model, dev_df, tok, device, args.eval_batch_size, args.max_length,
            args.organizer, args.dev_reference)
        record = {'epoch': epoch, 'train_total_loss': total[0] / num_examples,
                  'train_classification_loss': total[1] / num_examples,
                  'train_consistency_loss': total[2] / num_examples,
                  'learning_rate': scheduler.get_last_lr()[0], **scores}
        history.append(record)
        print(json.dumps(record, indent=2))
        improved = scores['weighted_f1'] > best_f1 + args.min_delta
        if improved:
            best_f1, best_epoch, stale = scores['weighted_f1'], epoch, 0
            model.save_pretrained(out / 'best_model', safe_serialization=True)
            tok.save_pretrained(out / 'best_model')
            preds.to_csv(out / 'official_predictions.csv', index=False)
            detailed.to_csv(out / 'dev_predictions_detailed.csv', index=False)
            write_predictions(out, preds.instance_id, detailed[DETAIL_COLUMNS].to_numpy(), preds.label)
            for key, value in report_tables(dev_df, preds, out).items():
                scores.setdefault(key, value)
            (out / 'pair_errors.json').write_text(json.dumps(errors, indent=2))
            (out / 'metrics.json').write_text(json.dumps({
                'model': args.model, 'best_epoch': epoch, 'consistency_kind': args.consistency_kind,
                'kl_weight': args.kl_weight, 'negative_weight': args.negative_weight,
                'classifier_type': args.classifier_type, 'focal_gamma': args.focal_gamma,
                'label_smoothing': args.label_smoothing,
                'scorer': 'organizer' if args.organizer else 'legacy', **scores}, indent=2))
            (out / 'classification_report.txt').write_text(
                classification_report(dev_df.label, preds.label, labels=LABELS, zero_division=0))
            pd.DataFrame(confusion_matrix(dev_df.label, preds.label, labels=LABELS),
                         index=LABELS, columns=LABELS).to_csv(out / 'confusion_matrix.csv')
        else:
            stale += 1
        hist = pd.DataFrame(history)
        hist.to_csv(out / 'epoch_metrics_df.csv', index=False)
        hist.to_csv(out / 'training_history.csv', index=False)
        hist.loc[hist.epoch == best_epoch].to_csv(out / 'best_epoch_df.csv', index=False)
        pd.DataFrame([json.loads((out / 'metrics.json').read_text())]).to_csv(out / 'results_df.csv', index=False)
        save_state(out, model, optimizer, scheduler, scaler, args, epoch,
                   best_epoch, best_f1, stale, history)
        if stale >= args.patience:
            print(f'Early stopping after epoch {epoch}; best epoch {best_epoch}')
            break
    print(f'Completed. Best epoch: {best_epoch}; Weighted F1: {best_f1:.6f}')
    print(f'Results in: {out.resolve()}')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default=MODEL)
    p.add_argument('--train-csv', type=Path, default=Path('data/train_preprocessed.csv'))
    p.add_argument('--dev-csv', type=Path, default=Path('data/dev_preprocessed.csv'))
    p.add_argument('--output-dir', type=Path, required=False, default=Path('outputs/kl_v1'))
    p.add_argument('--device', choices=('auto', 'cuda', 'mps', 'cpu'), default='auto')
    p.add_argument('--validate-only', action='store_true')
    p.add_argument('--epochs', type=int, default=12)
    p.add_argument('--patience', type=int, default=3)
    p.add_argument('--batch-size', type=int, default=1, help='Number of pair units per batch')
    p.add_argument('--eval-batch-size', type=int, default=2)
    p.add_argument('--grad-accum', type=int, default=4)
    p.add_argument('--max-length', type=int, default=128)
    p.add_argument('--learning-rate', type=float, default=1e-5)
    p.add_argument('--weight-decay', type=float, default=0.05)
    p.add_argument('--warmup-ratio', type=float, default=0.1)
    p.add_argument('--classifier-dropout', type=float, default=0.2)
    p.add_argument('--consistency-kind', choices=['kl', 'mse'], default='kl')
    p.add_argument('--kl-weight', type=float, default=0.1,
                   help='Auxiliary consistency coefficient (set 0 for matched CE-only control).')
    p.add_argument('--negative-weight', type=float, default=1.0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--min-delta', type=float, default=0.001)
    p.add_argument('--gradient-checkpointing', action='store_true')
    p.add_argument('--max-train-batches', type=int, default=0,
                   help='SMOKE TEST ONLY: use N training batches per epoch; not comparable scores.')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--classifier-type', choices=['standard', 'hierarchical'], default='standard')
    p.add_argument('--hierarchical-weight', type=float, default=1.)
    p.add_argument('--focal-gamma', type=float, default=0.)
    p.add_argument('--label-smoothing', type=float, default=0.)
    p.add_argument('--organizer', type=Path)
    p.add_argument('--dev-reference', type=Path)
    p.add_argument('--exclude-overlaps', action='store_true')
    args = p.parse_args(argv)
    if bool(args.organizer) != bool(args.dev_reference):
        p.error('--organizer and --dev-reference must be supplied together')
    if (not math.isfinite(args.focal_gamma) or args.focal_gamma < 0
            or not math.isfinite(args.hierarchical_weight) or args.hierarchical_weight < 0
            or not 0 <= args.label_smoothing < 1):
        p.error('Invalid focal, hierarchical or smoothing setting')
    if args.classifier_type == 'hierarchical' and (args.focal_gamma or args.label_smoothing):
        p.error('Focal loss and label smoothing are standard-classifier ablations')
    if args.focal_gamma and args.label_smoothing:
        p.error('Run focal loss and label smoothing as separate ablations')
    if any(x < 1 for x in (args.epochs, args.patience, args.batch_size,
                           args.eval_batch_size, args.grad_accum)):
        p.error('epochs, patience, batch size and grad accumulation must be positive')
    if (not 0 <= args.warmup_ratio < 1 or not math.isfinite(args.kl_weight)
            or args.kl_weight < 0 or not math.isfinite(args.negative_weight)
            or args.negative_weight <= 0):
        p.error('warmup_ratio must be [0,1), kl_weight >= 0 and negative_weight > 0')
    if args.max_train_batches < 0:
        p.error('max-train-batches cannot be negative')
    return args


def main():
    from hard_negative_augmentation import normalized_pair

    args = parse_args()
    seed_everything(args.seed)
    train_df, dev_df = load_data(args.train_csv, 'train'), load_data(args.dev_csv, 'dev')
    if (set(train_df.pair_id) & set(dev_df.pair_id)
            or set(train_df.instance_id) & set(dev_df.instance_id)):
        raise ValueError('Train/dev IDs overlap')
    if args.dev_reference:
        ref = load_data(args.dev_reference, 'reference')
        cols = ['pair_id', 'text1', 'text2', 'label']
        if not ref.set_index('instance_id')[cols].sort_index().equals(
                dev_df.set_index('instance_id')[cols].sort_index()):
            raise ValueError('Organizer reference does not match the validation input')
    heldout = {normalized_pair(a, b) for a, b in zip(dev_df.text1, dev_df.text2)}
    overlap = [normalized_pair(a, b) in heldout for a, b in zip(train_df.text1, train_df.text2)]
    excluded = train_df.pair_id.isin(train_df.loc[overlap, 'pair_id'])
    if excluded.any():
        if not args.exclude_overlaps:
            raise ValueError('Normalized train/dev text overlap; use --exclude-overlaps')
        if 'augmentation_source' in train_df:
            affected = train_df.loc[excluded]
            if (affected.augmentation_source.notna().any()
                    or train_df.augmentation_source.isin(affected.instance_id).any()):
                raise ValueError('Reviewed augmentation or its source overlaps held-out text')
        print(f'Excluding {int(excluded.sum())} rows from overlapping training groups')
        train_df = train_df.loc[~excluded].copy()
        if train_df.empty:
            raise ValueError('Overlap filtering left no training groups')
    print(f'Validated: train={len(train_df)} items/{train_df.pair_id.nunique()} groups, '
          f'dev={len(dev_df)} items/{dev_df.pair_id.nunique()} groups')
    if args.validate_only:
        return
    if args.device == 'auto':
        selected = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    else:
        selected = args.device
    device = torch.device(selected)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA selected but unavailable')
    if device.type == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS selected but unavailable')
    print('Device:', device, 'Model:', args.model)
    train(args, train_df, dev_df, device)


if __name__ == '__main__':
    main()
