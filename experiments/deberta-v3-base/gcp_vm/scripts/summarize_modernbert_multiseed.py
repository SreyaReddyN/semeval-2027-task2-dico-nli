"""Summarize ModernBERT multi-seed runs: lambda 0 vs 0.5, and the fixed 80/20 DeBERTa blend.

Writes all_runs.csv, summary_mean_std.csv, blend_vs_deberta_tests.csv to ~/dico_runs/modernbert_multiseed/.
"""
import json
from pathlib import Path

import numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

D = Path.home() / 'dico_runs/modernbert_multiseed'
ROOT = Path.home() / 'SemEval-2027-Task-2-DiCo-NLI'
DEB = Path.home() / 'dico_runs/DeBERTaV3Base_TwoStage_DiCoNLI/ensemble_exports/gcp_cejs_seed42'
LABELS = ['EQUIVALENCE', 'FORWARD_ENTAILMENT', 'BACKWARD_ENTAILMENT', 'NEGATIVE_OTHER']
DEBERTA = dict(weighted_f1=0.838696, soft_cons=0.924188, hard_cons=0.855596)

runs = [json.loads(p.read_text()) for p in sorted(D.glob('*/results.json'))]
df = pd.DataFrame(runs).sort_values(['lam', 'seed'])
df.to_csv(D / 'all_runs.csv', index=False)

metrics = [f'{v}_{m}' for v in ('single', 'bidirectional', 'blend80_20') for m in ('weighted_f1', 'soft_cons', 'hard_cons')]
summ = df.groupby('lam')[metrics + ['best_epoch', 'stopped_epoch', 'train_minutes']].agg(['mean', 'std', 'min', 'max', 'count'])
summ.to_csv(D / 'summary_mean_std.csv')

pd.set_option('display.width', 200)
print(f'Runs: {len(df)}  (lam/seed: {list(zip(df.lam, df.seed))})\n')
print(df[['lam', 'seed', 'best_epoch', 'stopped_epoch'] + metrics].to_string(index=False, float_format=lambda x: f'{x:.4f}'))
print('\nMean ± std by lambda:')
for v in ('single', 'bidirectional', 'blend80_20'):
    for m in ('weighted_f1', 'soft_cons', 'hard_cons'):
        c = f'{v}_{m}'
        parts = [f'lam={l:g}: {g[c].mean():.4f} ± {g[c].std():.4f}' for l, g in df.groupby('lam')]
        print(f'  {c:28s} ' + ' | '.join(parts))
print('\nPer-seed difference (lam 0.5 - lam 0):')
piv = df.pivot(index='seed', columns='lam')
for c in ['single_weighted_f1', 'bidirectional_soft_cons', 'bidirectional_hard_cons', 'blend80_20_weighted_f1']:
    d = (piv[c][0.5] - piv[c][0.0]).dropna()
    print(f'  {c:28s} ' + ', '.join(f'seed{s}: {x:+.4f}' for s, x in d.items()))
print('\nDeBERTa alone:', DEBERTA)

# Blend vs DeBERTa alone, per run: McNemar (exact) + paired bootstrap on weighted F1.
dev = pd.read_csv(ROOT / 'final_data/dev/dico_nli_dev_track1_participant_labeled.csv')
ids = dev.instance_id.astype(str).tolist(); gold = dev.label.map(LABELS.index).to_numpy()
deb = pd.read_csv(DEB / 'probabilities_bidirectional.csv').set_index('instance_id').loc[ids, ['p_' + l for l in LABELS]].to_numpy()
deb_pred = deb.argmax(1)
rng = np.random.default_rng(0); B = 10000
boot_idx = rng.integers(0, len(gold), size=(B, len(gold)))
tests = []
for p in sorted(D.glob('*/probabilities.npz')):
    z = np.load(p); assert list(z['instance_id']) == ids
    bp = z['p_blend80_20'].argmax(1)
    gained = int(((bp == gold) & (deb_pred != gold)).sum()); lost = int(((bp != gold) & (deb_pred == gold)).sum())
    pval = binomtest(gained, gained + lost, 0.5).pvalue if gained + lost else 1.0
    f = lambda pr, ix: f1_score(gold[ix], pr[ix], labels=range(4), average='weighted', zero_division=0)
    deltas = np.array([f(bp, ix) - f(deb_pred, ix) for ix in boot_idx])
    tests.append(dict(run=p.parent.name, became_correct=gained, became_wrong=lost, mcnemar_p=pval,
                      delta_f1=f(bp, np.arange(len(gold))) - f(deb_pred, np.arange(len(gold))),
                      ci_low=np.percentile(deltas, 2.5), ci_high=np.percentile(deltas, 97.5)))
tests = pd.DataFrame(tests); tests.to_csv(D / 'blend_vs_deberta_tests.csv', index=False)
print('\nBlend 80/20 vs DeBERTa alone (dev, per run):')
print(tests.to_string(index=False, float_format=lambda x: f'{x:+.4f}'))
