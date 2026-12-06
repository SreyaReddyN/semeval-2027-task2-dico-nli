"""DeBERTa + seed-averaged ModernBERT blends.

PRIMARY (declared before computing): 0.7 * DeBERTa + 0.3 * mean(bidirectional probs of all 6 ModernBERT runs).
Secondary: lambda-0 and lambda-0.5 3-seed averages; 80/20 weight (fixed in the original ensemble notebook).
Exploratory: full weight sweep (chosen-on-dev numbers, not for claims).
Outputs to ~/dico_runs/modernbert_multiseed/seed_ensemble/.
"""
import json, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

H = Path.home(); D = H / 'dico_runs/modernbert_multiseed'; OUT = D / 'seed_ensemble'; OUT.mkdir(exist_ok=True)
ROOT = H / 'SemEval-2027-Task-2-DiCo-NLI'; REF = ROOT / 'final_data/dev/dico_nli_dev_track1_reference.csv'
L = ['EQUIVALENCE', 'FORWARD_ENTAILMENT', 'BACKWARD_ENTAILMENT', 'NEGATIVE_OTHER']
dev = pd.read_csv(ROOT / 'final_data/dev/dico_nli_dev_track1_participant_labeled.csv')
ids = dev.instance_id.astype(str).tolist(); gold = dev.label.map(L.index).to_numpy()
deb = pd.read_csv(H / 'dico_runs/DeBERTaV3Base_TwoStage_DiCoNLI/ensemble_exports/gcp_cejs_seed42/probabilities_bidirectional.csv').set_index('instance_id').loc[ids, ['p_' + l for l in L]].to_numpy('float64')

mb = {}
for p in sorted(D.glob('lam*_seed*/probabilities.npz')):
    z = np.load(p); assert list(z['instance_id']) == ids; mb[p.parent.name] = z['p_bidirectional']
assert len(mb) == 6
avg = {'all6': np.mean(list(mb.values()), 0),
       'lam0_3seeds': np.mean([v for k, v in mb.items() if k.startswith('lam0_')], 0),
       'lam0.5_3seeds': np.mean([v for k, v in mb.items() if k.startswith('lam0.5_')], 0)}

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
deb_pred = deb.argmax(1)
def test(probs):
    bp = probs.argmax(1)
    gained = int(((bp == gold) & (deb_pred != gold)).sum()); lost = int(((bp != gold) & (deb_pred == gold)).sum())
    deltas = np.array([wf1(bp, ix) - wf1(deb_pred, ix) for ix in boot])
    return dict(became_correct=gained, became_wrong=lost, mcnemar_p=binomtest(gained, gained + lost, 0.5).pvalue if gained + lost else 1.0,
                ci_low=np.percentile(deltas, 2.5), ci_high=np.percentile(deltas, 97.5))

systems = [('deberta_alone', 'reference', deb)]
for k, v in avg.items(): systems.append((f'modernbert_{k}_alone', 'secondary', v))
systems.append(('PRIMARY_deb70_all6', 'primary (fixed in advance)', 0.7 * deb + 0.3 * avg['all6']))
for k in ('lam0_3seeds', 'lam0.5_3seeds'): systems.append((f'deb70_{k}', 'secondary', 0.7 * deb + 0.3 * avg[k]))
for k in avg: systems.append((f'deb80_{k}', 'secondary (80/20 fixed earlier)', 0.8 * deb + 0.2 * avg[k]))

rows = []
for name, role, probs in systems:
    r = dict(system=name, role=role, **official(name, probs))
    if name != 'deberta_alone' and not name.startswith('modernbert_'): r.update(test(probs))
    rows.append(r)
res = pd.DataFrame(rows); res.to_csv(OUT / 'seed_ensemble_results.csv', index=False)
pd.set_option('display.width', 220)
print(res.to_string(index=False, float_format=lambda x: f'{x:.4f}'))

sweep = [dict(modern=k, deberta_w=w, weighted_f1=wf1((w * deb + (1 - w) * v).argmax(1), np.arange(len(gold)))) for k, v in avg.items() for w in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4)]
sw = pd.DataFrame(sweep).pivot(index='modern', columns='deberta_w', values='weighted_f1'); sw.to_csv(OUT / 'weight_sweep_exploratory.csv')
print('\nExploratory weight sweep (weighted F1; DeBERTa weight in columns):'); print(sw.round(4).to_string())
np.savez_compressed(OUT / 'averaged_probabilities.npz', instance_id=np.array(ids), **{k: v for k, v in avg.items()})
