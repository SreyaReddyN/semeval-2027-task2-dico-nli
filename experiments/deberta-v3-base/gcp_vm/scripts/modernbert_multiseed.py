"""ModernBERT paired CE(+JS) training, one seed / one lambda per call.

Faithful port of repo notebook modernbert:notebooks/04_paired_ce_lambda_zero.ipynb
(identical to 02_reversal_aware_reproducible.ipynb except LAMBDA). Training loop,
pair construction, hyperparameters and selection rule are unchanged; only paths,
seed and lambda are arguments. After training it also scores:
  * single direction (official scorer)
  * bidirectional averaging (as notebook 04b)
  * fixed 80/20 blend with the verified GCP DeBERTa CE+JS seed-42 probabilities
"""
import argparse, json, random, subprocess, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_constant_schedule_with_warmup

ap = argparse.ArgumentParser()
ap.add_argument('--seed', type=int, required=True)
ap.add_argument('--lam', type=float, required=True)
args = ap.parse_args()
SEED, LAMBDA_CONSISTENCY = args.seed, args.lam

HOME = Path.home()
ROOT = HOME / 'SemEval-2027-Task-2-DiCo-NLI'
OUT = HOME / f'dico_runs/modernbert_multiseed/lam{LAMBDA_CONSISTENCY:g}_seed{SEED}'
DEBERTA = HOME / 'dico_runs/DeBERTaV3Base_TwoStage_DiCoNLI/ensemble_exports/gcp_cejs_seed42'
if (OUT / 'DONE').exists():
    print('Already done:', OUT); sys.exit(0)
OUT.mkdir(parents=True, exist_ok=True)

TRAIN = ROOT / 'final_data/train/dico_nli_train_track1_participant_labeled.csv'
DEV = ROOT / 'final_data/dev/dico_nli_dev_track1_participant_labeled.csv'
REFERENCE = ROOT / 'final_data/dev/dico_nli_dev_track1_reference.csv'
train_df = pd.read_csv(TRAIN); dev_df = pd.read_csv(DEV)
assert len(train_df) == 3042 and len(dev_df) == 660

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
set_seed(SEED)

MODEL_NAME = 'answerdotai/ModernBERT-base'
LABELS = ['EQUIVALENCE', 'FORWARD_ENTAILMENT', 'BACKWARD_ENTAILMENT', 'NEGATIVE_OTHER']
label2id = {s: i for i, s in enumerate(LABELS)}; id2label = {i: s for s, i in label2id.items()}
REVERSE_LABEL = {'EQUIVALENCE': 'EQUIVALENCE', 'FORWARD_ENTAILMENT': 'BACKWARD_ENTAILMENT',
                 'BACKWARD_ENTAILMENT': 'FORWARD_ENTAILMENT', 'NEGATIVE_OTHER': 'NEGATIVE_OTHER'}
REVERSE_INDEX = [0, 2, 1, 3]
MAX_LENGTH = 128; PAIR_BATCH_SIZE = 4; GRAD_ACCUM = 2; DEV_BATCH_SIZE = 8
EPOCHS = 50; PATIENCE = 3; MIN_DELTA = 0.001; LR = 2e-5; WEIGHT_DECAY = 0.01

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

rows = train_df.reset_index(drop=True).to_dict('records')
lookup = defaultdict(list)
for i, r in enumerate(rows):
    lookup[(str(r['text1']), str(r['text2']), str(r['label']))].append(i)
used = set(); paired_rows = []; matched = synthesized = 0
for i, r in enumerate(rows):
    if i in used: continue
    used.add(i)
    rl = REVERSE_LABEL[str(r['label'])]
    j = next((j for j in lookup.get((str(r['text2']), str(r['text1']), rl), []) if j not in used), None)
    if j is not None:
        used.add(j); reverse = rows[j]; matched += 1
    else:
        reverse = {'text1': r['text2'], 'text2': r['text1'], 'label': rl}; synthesized += 1
    paired_rows.append((r, reverse))
assert len(used) == len(rows) and len(paired_rows) == 1759 and matched == 1283

class ReversalPairDataset(Dataset):
    def __init__(self, pairs): self.pairs = pairs
    def __len__(self): return len(self.pairs)
    def __getitem__(self, idx):
        first, reverse = self.pairs[idx]
        a = tokenizer(str(first['text1']), str(first['text2']), truncation=True, max_length=MAX_LENGTH, padding='max_length', return_tensors='pt')
        b = tokenizer(str(reverse['text1']), str(reverse['text2']), truncation=True, max_length=MAX_LENGTH, padding='max_length', return_tensors='pt')
        item = {('ab_' + k): v.squeeze(0) for k, v in a.items()}
        item.update({('ba_' + k): v.squeeze(0) for k, v in b.items()})
        item['ab_labels'] = torch.tensor(label2id[str(first['label'])], dtype=torch.long)
        item['ba_labels'] = torch.tensor(label2id[str(reverse['label'])], dtype=torch.long)
        return item

class DevDataset(Dataset):
    def __init__(self, df): self.df = df.reset_index(drop=True)
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        t = tokenizer(str(r.text1), str(r.text2), truncation=True, max_length=MAX_LENGTH, padding='max_length', return_tensors='pt')
        item = {k: v.squeeze(0) for k, v in t.items()}
        item['labels'] = torch.tensor(label2id[str(r.label)], dtype=torch.long)
        return item

g = torch.Generator(); g.manual_seed(SEED)
train_loader = DataLoader(ReversalPairDataset(paired_rows), batch_size=PAIR_BATCH_SIZE, shuffle=True, generator=g, num_workers=0)
dev_loader = DataLoader(DevDataset(dev_df), batch_size=DEV_BATCH_SIZE, shuffle=False)

set_seed(SEED)
device = torch.device('cuda')
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=4, label2id=label2id, id2label=id2label, attn_implementation='sdpa').to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = get_constant_schedule_with_warmup(optimizer, num_warmup_steps=50)
scaler = torch.amp.GradScaler('cuda')

import transformers, sklearn
CONFIG = dict(experiment=f'ModernBERT paired multi-seed, lambda {LAMBDA_CONSISTENCY:g}', source_notebook='modernbert:notebooks/04_paired_ce_lambda_zero.ipynb',
              model_name=MODEL_NAME, seed=SEED, max_length=MAX_LENGTH, pair_batch_size=PAIR_BATCH_SIZE, grad_accum=GRAD_ACCUM,
              dev_batch_size=DEV_BATCH_SIZE, max_epochs=EPOCHS, patience=PATIENCE, min_delta=MIN_DELTA, lr=LR, weight_decay=WEIGHT_DECAY,
              lambda_consistency=LAMBDA_CONSISTENCY, training_pairs=len(paired_rows), matched_reversed_pairs=matched,
              synthesized_reversals=synthesized, torch=torch.__version__, transformers=transformers.__version__, sklearn=sklearn.__version__,
              python=sys.version, cuda_device=torch.cuda.get_device_name(0), schedule='constant_with_50_warmup_steps', selection_metric='dev_weighted_f1')
(OUT / 'training_config.json').write_text(json.dumps(CONFIG, indent=2))

def js_reversal_loss(la, lb):
    p = F.softmax(la.float(), dim=-1); q = F.softmax(lb.float(), dim=-1)[:, REVERSE_INDEX]
    m = (p + q) / 2; eps = 1e-8
    kl_pm = (p * (p.clamp_min(eps).log() - m.clamp_min(eps).log())).sum(-1)
    kl_qm = (q * (q.clamp_min(eps).log() - m.clamp_min(eps).log())).sum(-1)
    return (0.5 * (kl_pm + kl_qm)).mean()

def predict_loader(loader):
    model.eval(); P, G = [], []
    with torch.no_grad():
        for batch in loader:
            G.extend(batch['labels'].tolist())
            inputs = {k: v.to(device) for k, v in batch.items() if k != 'labels'}
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                P.extend(model(**inputs).logits.argmax(-1).cpu().tolist())
    return np.array(P), np.array(G)

best_f1 = -1.0; best_epoch = None; bad = 0; history = []; t0 = time.time()
for epoch in range(EPOCHS):
    model.train(); optimizer.zero_grad(set_to_none=True); tl = tc = tj = 0.0
    for bi, batch in enumerate(train_loader):
        la_ = batch['ab_labels'].to(device); lb_ = batch['ba_labels'].to(device)
        ia = {k[3:]: v.to(device) for k, v in batch.items() if k.startswith('ab_') and k != 'ab_labels'}
        ib = {k[3:]: v.to(device) for k, v in batch.items() if k.startswith('ba_') and k != 'ba_labels'}
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            lga = model(**ia).logits; lgb = model(**ib).logits
        ce = (F.cross_entropy(lga.float(), la_) + F.cross_entropy(lgb.float(), lb_)) / 2
        js = js_reversal_loss(lga, lgb)
        loss = ce + LAMBDA_CONSISTENCY * js
        tl += loss.item(); tc += ce.item(); tj += js.item()
        gs = (bi // GRAD_ACCUM) * GRAD_ACCUM; gl = min(GRAD_ACCUM, len(train_loader) - gs)
        scaler.scale(loss / gl).backward()
        if (bi + 1) % GRAD_ACCUM == 0 or bi + 1 == len(train_loader):
            scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            old = scaler.get_scale(); scaler.step(optimizer); scaler.update()
            if scaler.get_scale() >= old: scheduler.step()
            optimizer.zero_grad(set_to_none=True)
    pred, gold = predict_loader(dev_loader)
    f1 = f1_score(gold, pred, labels=list(range(4)), average='weighted', zero_division=0)
    n = len(train_loader)
    history.append(dict(epoch=epoch + 1, train_loss=tl / n, train_classification_loss=tc / n, train_consistency_loss=tj / n, dev_weighted_f1=f1))
    pd.DataFrame(history).to_csv(OUT / 'training_history.csv', index=False)
    msg = f'EPOCH {epoch+1} loss={tl/n:.4f} ce={tc/n:.4f} js={tj/n:.4f} dev_f1={f1:.4f} elapsed={(time.time()-t0)/60:.1f}m'
    if f1 > best_f1 + MIN_DELTA:
        best_f1, best_epoch, bad = f1, epoch + 1, 0
        model.save_pretrained(OUT / 'best_model', safe_serialization=True); tokenizer.save_pretrained(OUT / 'best_model')
        msg += ' [saved best]'
    else:
        bad += 1; msg += f' [no improvement {bad}/{PATIENCE}]'
    print(msg, flush=True)
    if bad >= PATIENCE: break
stopped_epoch = len(history); train_minutes = (time.time() - t0) / 60
del model, optimizer; torch.cuda.empty_cache()

# ---------- Evaluation: single, bidirectional, fixed 80/20 blend ----------
model = AutoModelForSequenceClassification.from_pretrained(OUT / 'best_model', attn_implementation='sdpa').to(device).eval()
ids = dev_df.instance_id.astype(str).tolist()

pred_single_ckpt, _ = predict_loader(dev_loader)  # notebook-04 style (fp16 autocast)

@torch.inference_mode()
def probs(left, right):
    out = []
    for s in range(0, len(left), 16):
        enc = tokenizer([str(x) for x in left[s:s+16]], [str(x) for x in right[s:s+16]], max_length=MAX_LENGTH, padding='max_length', truncation=True, return_tensors='pt')
        out.append(torch.softmax(model(**{k: v.to(device) for k, v in enc.items()}).logits.float(), -1).cpu().numpy())
    return np.concatenate(out).astype('float64')

p_ab = probs(dev_df.text1.tolist(), dev_df.text2.tolist())
p_ba = probs(dev_df.text2.tolist(), dev_df.text1.tolist())
p_bi = 0.5 * (p_ab + p_ba[:, REVERSE_INDEX])

deb = pd.read_csv(DEBERTA / 'probabilities_bidirectional.csv').set_index('instance_id').loc[ids, ['p_' + l for l in LABELS]].to_numpy('float64')
manifest = json.loads((DEBERTA / 'manifest.json').read_text())
assert manifest['checkpoint_md5'] == '852527acb8cda1ca79877997a7370df5'
p_blend = 0.8 * deb + 0.2 * p_bi
np.savez_compressed(OUT / 'probabilities.npz', instance_id=np.array(ids), p_original=p_ab, p_reverse=p_ba, p_bidirectional=p_bi, p_blend80_20=p_blend, labels=np.array(LABELS))

def score(name, pred_idx):
    f = OUT / f'{name}_dev_predictions.csv'
    pd.DataFrame({'instance_id': ids, 'label': [id2label[int(i)] for i in pred_idx]}).to_csv(f, index=False)
    d = OUT / f'scores_{name}'
    r = subprocess.run([sys.executable, '-m', 'evaluation_functions', '--gold', str(REFERENCE), '--predictions', str(f), '--output-dir', str(d)], cwd=str(ROOT), capture_output=True, text=True)
    if r.returncode: raise RuntimeError(r.stdout + r.stderr)
    sc = {}
    for line in next(d.rglob('scores.txt')).read_text().splitlines():
        if ':' in line:
            k, v = line.split(':', 1)
            if k.strip() in ('weighted_f1', 'soft_cons', 'hard_cons'): sc[k.strip()] = float(v)
    return sc

res = dict(seed=SEED, lam=LAMBDA_CONSISTENCY, best_epoch=best_epoch, stopped_epoch=stopped_epoch, best_dev_f1_training=best_f1,
           train_minutes=round(train_minutes, 1), single_fp16_vs_fp32_argmax_diff=int((pred_single_ckpt != p_ab.argmax(1)).sum()))
for name, idx in [('single', pred_single_ckpt), ('bidirectional', p_bi.argmax(1)), ('blend80_20', p_blend.argmax(1))]:
    for k, v in score(name, idx).items(): res[f'{name}_{k}'] = v
(OUT / 'results.json').write_text(json.dumps(res, indent=2))
print('RESULT', json.dumps(res), flush=True)
(OUT / 'DONE').write_text(time.strftime('%F %T'))
