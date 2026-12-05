"""Multi-seed Stage 2 runner: paired CE-only vs paired CE+JS, from the same VM Stage 1 checkpoint.

Code is taken from the two GCP notebooks (SemEval_2027_DeBERTa_v3_Base_Two_Stage_CE_JS_GCP.ipynb and
..._CE_Control_Fixed_Checkpoint_GCP.ipynb) unchanged, except:
  * SEED is a CLI argument (drives seed_all and the DataLoader shuffle generator);
  * early stopping is disabled by default (full 6-epoch schedule, so lambda reaches LAMBDA_END);
  * best-by-dev-weighted-F1 checkpoint selection is kept, as in the notebooks;
  * per-epoch history also records bidirectional dev F1;
  * outputs go to OUT/multiseed/<objective>_lam<end>_seed<N>/.

Usage: python3 stage2_multiseed.py --objective ce|ce_js --seed 42 [--lambda-end 0.5]
"""
import argparse, os, json, random, math, gc, subprocess, sys, time, hashlib, shutil
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score
from tqdm.auto import tqdm

ap = argparse.ArgumentParser()
ap.add_argument('--objective', choices=['ce', 'ce_js'], required=True)
ap.add_argument('--seed', type=int, required=True)
ap.add_argument('--lambda-start', type=float, default=0.1)
ap.add_argument('--lambda-end', type=float, default=0.5)
ap.add_argument('--epochs', type=int, default=6)
ap.add_argument('--patience', type=int, default=0, help='0 = no early stopping (full schedule)')
args = ap.parse_args()

if not torch.cuda.is_available():
    raise RuntimeError('CUDA GPU required')

OUT = Path.home()/'dico_runs'/'DeBERTaV3Base_TwoStage_DiCoNLI'
ROOT = Path.home()/'SemEval-2027-Task-2-DiCo-NLI'
TRAIN = ROOT/'final_data/train/dico_nli_train_track1_participant_labeled.csv'
DEV = ROOT/'final_data/dev/dico_nli_dev_track1_participant_labeled.csv'
REFERENCE = ROOT/'final_data/dev/dico_nli_dev_track1_reference.csv'
STAGE1_CKPT = OUT/'stage1_ce_only'/'best_model'
for p in [TRAIN, DEV, REFERENCE, STAGE1_CKPT/'config.json', STAGE1_CKPT/'model.safetensors']:
    if not p.is_file(): raise FileNotFoundError(p)

lam_tag = 'lam0' if args.objective == 'ce' else f'lam{args.lambda_end:g}'
RUN = OUT/'multiseed'/f'{args.objective}_{lam_tag}_seed{args.seed}'
if (RUN/'DONE').is_file():
    print('Already complete:', RUN); sys.exit(0)
if RUN.exists():
    shutil.rmtree(RUN)  # partial run from an interrupted attempt: start clean
RUN.mkdir(parents=True)

train_df = pd.read_csv(TRAIN)
dev_df = pd.read_csv(DEV)
needed = {'instance_id', 'text1', 'text2', 'label'}
assert needed.issubset(train_df.columns) and needed.issubset(dev_df.columns)
assert not (set(train_df.instance_id) & set(dev_df.instance_id))

# ---- notebook cell 8 (constants), SEED from CLI ----
SEED = args.seed
MODEL_NAME = 'microsoft/deberta-v3-base'
LABELS = ['EQUIVALENCE', 'FORWARD_ENTAILMENT', 'BACKWARD_ENTAILMENT', 'NEGATIVE_OTHER']
label2id = {v: i for i, v in enumerate(LABELS)}
id2label = {i: v for v, i in label2id.items()}
REVERSE_LABEL = {'EQUIVALENCE': 'EQUIVALENCE', 'FORWARD_ENTAILMENT': 'BACKWARD_ENTAILMENT',
                 'BACKWARD_ENTAILMENT': 'FORWARD_ENTAILMENT', 'NEGATIVE_OTHER': 'NEGATIVE_OTHER'}
REVERSE_INDEX = [label2id[REVERSE_LABEL[v]] for v in LABELS]
assert REVERSE_INDEX == [0, 2, 1, 3]
MAX_LENGTH = 128
STAGE2_PAIR_BATCH_SIZE = 2
STAGE2_ACCUM_STEPS = 4
DEV_BATCH_SIZE = 16
STAGE2_EPOCHS = args.epochs
STAGE2_PATIENCE = args.patience
STAGE2_LR = 5e-6
WEIGHT_DECAY = 0.01
WARMUP_FRACTION = 0.06
LAMBDA_START = args.lambda_start
LAMBDA_END = args.lambda_end
DEVICE = torch.device('cuda')

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
seed_all(SEED)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=str))

def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()

write_json(RUN/'run_config.json', dict(
    objective=args.objective, seed=SEED, lambda_start=LAMBDA_START if args.objective == 'ce_js' else 0.0,
    lambda_end=LAMBDA_END if args.objective == 'ce_js' else 0.0, epochs=STAGE2_EPOCHS,
    patience=STAGE2_PATIENCE or 'none (full schedule)', lr=STAGE2_LR, pair_batch=STAGE2_PAIR_BATCH_SIZE,
    accum=STAGE2_ACCUM_STEPS, weight_decay=WEIGHT_DECAY, warmup_fraction=WARMUP_FRACTION,
    max_length=MAX_LENGTH, select_metric='weighted_f1 (single-direction dev)',
    stage1_checkpoint=str(STAGE1_CKPT), stage1_md5=md5(STAGE1_CKPT/'model.safetensors'),
    torch=torch.__version__, gpu=torch.cuda.get_device_name(0), started=time.strftime('%Y-%m-%d %H:%M:%S')))

# ---- notebook cell 10 (pairing + datasets) ----
rows = train_df.reset_index(drop=True).to_dict('records')
lookup = defaultdict(list)
for i, row in enumerate(rows):
    lookup[(str(row['text1']), str(row['text2']), str(row['label']))].append(i)
used = set(); paired_rows = []; matched = 0; synthetic = 0
for i, row in enumerate(rows):
    if i in used: continue
    used.add(i)
    reversed_key = (str(row['text2']), str(row['text1']), REVERSE_LABEL[str(row['label'])])
    j = next((j for j in lookup.get(reversed_key, []) if j not in used), None)
    if j is None:
        reverse = {'text1': row['text2'], 'text2': row['text1'], 'label': REVERSE_LABEL[str(row['label'])]}
        synthetic += 1
    else:
        reverse = rows[j]; used.add(j); matched += 1
    paired_rows.append((row, reverse))
assert (len(rows), len(paired_rows), matched, synthetic) == (3042, 1759, 1283, 476)

class SingleDataset(Dataset):
    def __init__(self, df): self.df = df.reset_index(drop=True)
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        row = self.df.iloc[i]
        enc = tokenizer(str(row.text1), str(row.text2), max_length=MAX_LENGTH, truncation=True,
                        padding='max_length', return_tensors='pt')
        item = {key: value.squeeze(0) for key, value in enc.items()}
        item['labels'] = torch.tensor(label2id[str(row.label)], dtype=torch.long)
        return item

class PairedDataset(Dataset):
    def __init__(self, pairs): self.pairs = pairs
    def __len__(self): return len(self.pairs)
    def __getitem__(self, i):
        first, reverse = self.pairs[i]
        item = {}
        for prefix, row in [('ab', first), ('ba', reverse)]:
            enc = tokenizer(str(row['text1']), str(row['text2']), max_length=MAX_LENGTH,
                            truncation=True, padding='max_length', return_tensors='pt')
            item.update({prefix+'_'+key: value.squeeze(0) for key, value in enc.items()})
            item[prefix+'_labels'] = torch.tensor(label2id[str(row['label'])], dtype=torch.long)
        return item

def loader(dataset, batch_size, shuffle=False, seed=SEED):
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=gen,
                      pin_memory=True, num_workers=0)
stage2_loader = loader(PairedDataset(paired_rows), STAGE2_PAIR_BATCH_SIZE, shuffle=True)

# ---- notebook cell 12 (inference + scoring) ----
@torch.inference_mode()
def predict_model(model, df, bidirectional=False):
    model.eval()
    preds = []
    for start in range(0, len(df), DEV_BATCH_SIZE):
        chunk = df.iloc[start:start+DEV_BATCH_SIZE]
        first = tokenizer(chunk.text1.astype(str).tolist(), chunk.text2.astype(str).tolist(),
                          padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors='pt')
        first = {key: value.to(DEVICE) for key, value in first.items()}
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            scores = model(**first).logits.float()
        prob = F.softmax(scores, dim=-1)
        if bidirectional:
            rev = tokenizer(chunk.text2.astype(str).tolist(), chunk.text1.astype(str).tolist(),
                            padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors='pt')
            rev = {key: value.to(DEVICE) for key, value in rev.items()}
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                reverse_scores = model(**rev).logits.float()
            prob = (prob + F.softmax(reverse_scores, dim=-1)[:, REVERSE_INDEX]) / 2
        preds.extend(prob.argmax(-1).cpu().tolist())
    return np.asarray(preds, dtype=int)

def metric_f1(pred):
    gold = np.asarray([label2id[s] for s in dev_df.label])
    return float(f1_score(gold, pred, average='weighted', labels=list(range(4)), zero_division=0))

def write_predictions(df, pred, path):
    output = pd.DataFrame({'instance_id': df.instance_id.to_numpy(),
                           'label': [id2label[int(x)] for x in pred]})
    assert output.instance_id.is_unique and len(output) == len(df)
    output.to_csv(path, index=False)

def official_score(pred_path, score_dir):
    score_dir = Path(score_dir); score_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run([sys.executable, '-m', 'evaluation_functions',
        '--gold', str(REFERENCE), '--predictions', str(pred_path), '--output-dir', str(score_dir)],
        cwd=str(ROOT), text=True, capture_output=True)
    if proc.returncode:
        raise RuntimeError('Official scorer failed:\n'+proc.stdout+'\n'+proc.stderr)
    s = json.loads((score_dir/'scores.json').read_text())
    return dict(weighted_f1=s['classification']['weighted_f1'],
                soft_cons=s['consistency']['soft_cons'], hard_cons=s['consistency']['hard_cons'])

# ---- notebook cell 18 (JS loss) ----
def js_reversal(logits_ab, logits_ba):
    p = F.softmax(logits_ab.float(), dim=-1)
    q = F.softmax(logits_ba.float(), dim=-1)[:, REVERSE_INDEX]
    m = (p + q) / 2
    eps = 1e-8
    kl_p = (p*(p.clamp_min(eps).log()-m.clamp_min(eps).log())).sum(dim=-1)
    kl_q = (q*(q.clamp_min(eps).log()-m.clamp_min(eps).log())).sum(dim=-1)
    return (0.5*(kl_p+kl_q)).mean()

# ---- Stage 2 training (same loop for both objectives; JS only when objective == ce_js) ----
def train_stage2():
    seed_all(SEED)
    best_dir = RUN/'best_model'
    model = AutoModelForSequenceClassification.from_pretrained(str(STAGE1_CKPT)).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=STAGE2_LR, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = math.ceil(len(stage2_loader)/STAGE2_ACCUM_STEPS)
    total_steps = steps_per_epoch*STAGE2_EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps*WARMUP_FRACTION), total_steps)
    scaler = torch.amp.GradScaler('cuda')
    use_js = args.objective == 'ce_js'
    best = -1.; bad = 0; updates = 0; history = []
    for epoch in range(STAGE2_EPOCHS):
        t0 = time.time()
        model.train(); optimizer.zero_grad(set_to_none=True)
        total = total_ce = total_js = total_lambda = 0.
        for i, batch in enumerate(tqdm(stage2_loader, desc=f'{RUN.name} epoch {epoch+1}/{STAGE2_EPOCHS}',
                                       mininterval=30)):
            targets_ab = batch['ab_labels'].to(DEVICE)
            targets_ba = batch['ba_labels'].to(DEVICE)
            inputs_ab = {key[3:]: value.to(DEVICE) for key, value in batch.items() if key.startswith('ab_') and key != 'ab_labels'}
            inputs_ba = {key[3:]: value.to(DEVICE) for key, value in batch.items() if key.startswith('ba_') and key != 'ba_labels'}
            frac = updates/max(1, total_steps-1)
            lam = (LAMBDA_START+(LAMBDA_END-LAMBDA_START)*frac) if use_js else 0.0
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                logits_ab = model(**inputs_ab).logits
                logits_ba = model(**inputs_ba).logits
            ce = 0.5*(F.cross_entropy(logits_ab.float(), targets_ab)+F.cross_entropy(logits_ba.float(), targets_ba))
            if use_js:
                js = js_reversal(logits_ab, logits_ba)
                loss = ce+lam*js
            else:
                with torch.no_grad():
                    js = js_reversal(logits_ab, logits_ba)  # logged only, not in the loss
                loss = ce
            total += loss.item(); total_ce += ce.item(); total_js += js.item(); total_lambda += lam
            group_start = (i//STAGE2_ACCUM_STEPS)*STAGE2_ACCUM_STEPS
            group_size = min(STAGE2_ACCUM_STEPS, len(stage2_loader)-group_start)
            scaler.scale(loss/group_size).backward()
            if ((i+1) % STAGE2_ACCUM_STEPS == 0) or (i+1 == len(stage2_loader)):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                prev_scale = scaler.get_scale()
                scaler.step(optimizer); scaler.update()
                if scaler.get_scale() >= prev_scale: scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                updates += 1
        f1 = metric_f1(predict_model(model, dev_df))
        f1_bidir = metric_f1(predict_model(model, dev_df, bidirectional=True))
        n = len(stage2_loader)
        history.append(dict(epoch=epoch+1, train_total_loss=total/n, train_ce=total_ce/n, train_js=total_js/n,
                            avg_lambda=total_lambda/n, end_lambda=lam, dev_weighted_f1=f1,
                            dev_weighted_f1_bidir=f1_bidir, seconds=round(time.time()-t0, 1)))
        pd.DataFrame(history).to_csv(RUN/'history.csv', index=False)
        print(f'EPOCH {epoch+1} {RUN.name} F1={f1:.6f} F1_bidir={f1_bidir:.6f} '
              f'lambda_end={lam:.4f} js={total_js/n:.5f} ({time.time()-t0:.0f}s)', flush=True)
        if f1 > best+1e-6:
            best = f1; bad = 0
            model.save_pretrained(best_dir, safe_serialization=True)
            tokenizer.save_pretrained(best_dir)
            write_json(RUN/'best_summary.json', dict(best_epoch=epoch+1, best_dev_weighted_f1=best,
                                                     started_from=str(STAGE1_CKPT)))
        else:
            bad += 1
            if STAGE2_PATIENCE and bad >= STAGE2_PATIENCE:
                print('Early stopping'); break
    del model, optimizer, scheduler, scaler
    gc.collect(); torch.cuda.empty_cache()
    return best_dir

best_dir = train_stage2()

# ---- official scoring of the selected checkpoint, both inference modes ----
saved = AutoModelForSequenceClassification.from_pretrained(str(best_dir)).to(DEVICE)
results = dict(run=RUN.name, objective=args.objective, seed=SEED,
               lambda_end=LAMBDA_END if args.objective == 'ce_js' else 0.0,
               best_epoch=json.loads((RUN/'best_summary.json').read_text())['best_epoch'])
for mode, bidir in [('single', False), ('bidirectional', True)]:
    pred = predict_model(saved, dev_df, bidirectional=bidir)
    path = RUN/f'dev_predictions_{mode}.csv'
    write_predictions(dev_df, pred, path)
    s = official_score(path, RUN/f'official_{mode}')
    for k, v in s.items(): results[f'{mode}_{k}'] = v
write_json(RUN/'results.json', results)
(RUN/'DONE').write_text(time.strftime('%Y-%m-%d %H:%M:%S')+'\n')
print('RESULT', json.dumps(results), flush=True)
