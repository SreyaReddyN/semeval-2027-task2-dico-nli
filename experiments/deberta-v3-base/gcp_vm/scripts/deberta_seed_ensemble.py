"""Seed-averaged DeBERTa (6 multi-seed checkpoints) alone and blended with seed-averaged ModernBERT.

Inference identical to ~/export_gcp_deberta_probabilities.py (slow tokenizer, dynamic padding,
max_length 128, fp16 autocast, reverse alignment [0,2,1,3]). Each checkpoint's bidirectional argmax
must reproduce that run's saved dev_predictions_bidirectional.csv, otherwise the script stops.

PRIMARY (declared before computing):
  P1  mean of 6 DeBERTa bidirectional probs, alone
  P2  0.7 * DeBERTa-6 mean + 0.3 * ModernBERT-6 mean
Baseline for significance tests: DeBERTa CE+JS seed 42 alone (the model used so far).
"""
import subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from scipy.stats import binomtest
from sklearn.metrics import f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification

H = Path.home(); MS = H / 'dico_runs/DeBERTaV3Base_TwoStage_DiCoNLI/multiseed'
OUT = H / 'dico_runs/modernbert_multiseed/seed_ensemble/deberta_seed_avg'; OUT.mkdir(parents=True, exist_ok=True)
ROOT = H / 'SemEval-2027-Task-2-DiCo-NLI'; REF = ROOT / 'final_data/dev/dico_nli_dev_track1_reference.csv'
L = ['EQUIVALENCE', 'FORWARD_ENTAILMENT', 'BACKWARD_ENTAILMENT', 'NEGATIVE_OTHER']; REV = [0, 2, 1, 3]
dev = pd.read_csv(ROOT / 'final_data/dev/dico_nli_dev_track1_participant_labeled.csv')
ids = dev.instance_id.astype(str).tolist(); gold = dev.label.map(L.index).to_numpy()
device = torch.device('cuda')
tok = AutoTokenizer.from_pretrained('microsoft/deberta-v3-base', use_fast=False)

@torch.inference_mode()
def infer(model):
    o, r = [], []
    for s in range(0, len(dev), 16):
        part = dev.iloc[s:s+16]; a = part.text1.astype(str).tolist(); b = part.text2.astype(str).tolist()
        def get(x, y):
            inp = {k: v.to(device) for k, v in tok(x, y, padding=True, truncation=True, max_length=128, return_tensors='pt').items()}
            with torch.autocast('cuda', dtype=torch.float16):
                lg = model(**inp).logits.float()
            return F.softmax(lg, -1).cpu().numpy().astype(np.float64)
        o.append(get(a, b)); r.append(get(b, a)[:, REV])
    o = np.concatenate(o); r = np.concatenate(r)
    return o, r, (o + r) / 2

deb = {}
for run in sorted(p.name for p in MS.iterdir() if (p / 'DONE').exists()):
    cache = OUT / f'{run}_probabilities.npz'
    saved = pd.read_csv(MS / run / 'dev_predictions_bidirectional.csv').set_index('instance_id').loc[ids, 'label'].to_numpy()
    if cache.exists():
        bi = np.load(cache)['p_bidirectional']
    else:
        model = AutoModelForSequenceClassification.from_pretrained(MS / run / 'best_model').to(device).eval()
        assert [model.config.id2label[i] for i in range(4)] == L
        o, r, bi = infer(model)
        del model; torch.cuda.empty_cache()
    mism = int((np.array(L)[bi.argmax(1)] != saved).sum())
    print(f'{run}: {mism}/660 mismatches vs saved bidirectional predictions', flush=True)
    if mism: raise SystemExit(f'STOP: {run} does not reproduce its saved predictions')
    if not cache.exists(): np.savez_compressed(cache, instance_id=np.array(ids), p_original=o, p_reverse_aligned=r, p_bidirectional=bi)
    deb[run] = bi
assert len(deb) == 6

ref = pd.read_csv(H / 'dico_runs/DeBERTaV3Base_TwoStage_DiCoNLI/ensemble_exports/gcp_cejs_seed42/probabilities_bidirectional.csv').set_index('instance_id').loc[ids, ['p_' + l for l in L]].to_numpy()
assert (ref.argmax(1) == deb['ce_js_lam0.5_seed42'].argmax(1)).all()
mb_avg = np.load(H / 'dico_runs/modernbert_multiseed/seed_ensemble/averaged_probabilities.npz')
mb6, mb0, mb5 = mb_avg['all6'], mb_avg['lam0_3seeds'], mb_avg['lam0.5_3seeds']
d6 = np.mean(list(deb.values()), 0)
dce = np.mean([v for k, v in deb.items() if k.startswith('ce_lam0')], 0)
djs = np.mean([v for k, v in deb.items() if k.startswith('ce_js')], 0)

def official(name, probs):
    f = OUT / f'{name}_predictions.csv'
    pd.DataFrame({'instance_id': ids, 'label': [L[i] for i in probs.argmax(1)]}).to_csv(f, index=False)
    d = OUT / 'official_scores' / name
    r = subprocess.run([sys.executable, '-m', 'evaluation_functions', '--gold', str(REF), '--predictions', str(f), '--output-dir', str(d)], cwd=str(ROOT), capture_output=True, text=True)
    if r.returncode: raise RuntimeError(r.stdout + r.stderr)
    sc = {}
    for line in next(d.rglob('scores.txt')).read_text().splitlines():
        if ':' in line:
            k, v = line.split(':', 1)
            if k.strip() in ('weighted_f1', 'soft_cons', 'hard_cons'): sc[k.strip()] = float(v)
    return sc

rng = np.random.default_rng(0); boot = rng.integers(0, len(gold), size=(10000, len(gold)))
wf1 = lambda pr, ix: f1_score(gold[ix], pr[ix], labels=range(4), average='weighted', zero_division=0)
base = ref.argmax(1)
def test(p):
    bp = p.argmax(1); g_ = int(((bp == gold) & (base != gold)).sum()); l_ = int(((bp != gold) & (base == gold)).sum())
    dl = np.array([wf1(bp, ix) - wf1(base, ix) for ix in boot])
    return dict(became_correct=g_, became_wrong=l_, mcnemar_p=binomtest(g_, g_ + l_, 0.5).pvalue if g_ + l_ else 1.0, ci_low=np.percentile(dl, 2.5), ci_high=np.percentile(dl, 97.5))

systems = [('deberta_seed42_alone', 'baseline', ref),
           ('P1_deberta_avg6_alone', 'primary', d6),
           ('P2_deb6_70_mb6_30', 'primary', 0.7 * d6 + 0.3 * mb6),
           ('deberta_avg3_ce_alone', 'secondary', dce), ('deberta_avg3_cejs_alone', 'secondary', djs),
           ('deb6_80_mb6_20', 'secondary', 0.8 * d6 + 0.2 * mb6),
           ('deb6_70_mb0_30', 'secondary', 0.7 * d6 + 0.3 * mb0), ('deb6_70_mb05_30', 'secondary', 0.7 * d6 + 0.3 * mb5)]
rows = []
for name, role, p in systems:
    r = dict(system=name, role=role, **official(name, p))
    if role != 'baseline': r.update(test(p))
    rows.append(r)
res = pd.DataFrame(rows); res.to_csv(OUT / 'deberta_seed_ensemble_results.csv', index=False)
pd.set_option('display.width', 220)
print(res.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
sw = pd.DataFrame([dict(deberta_w=w, weighted_f1=wf1((w * d6 + (1 - w) * mb6).argmax(1), np.arange(len(gold)))) for w in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4)])
sw.to_csv(OUT / 'weight_sweep_exploratory.csv', index=False)
print('\nExploratory sweep, DeBERTa-6 + ModernBERT-6:'); print(sw.round(4).to_string(index=False))
np.savez_compressed(OUT / 'deberta_averaged_probabilities.npz', instance_id=np.array(ids), all6=d6, ce_3seeds=dce, cejs_3seeds=djs)
