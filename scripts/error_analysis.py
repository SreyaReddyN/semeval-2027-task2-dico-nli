"""Analyses for the Track 1 paper, from saved dev outputs only (no training).

Writes ~/dico_runs/dico_track1_reversal/paper_analysis/{*.csv,*.json,*.pdf}.
Pair/twin information from the reference file is used ONLY for evaluation here, never by any model.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

H = Path.home(); R = H / 'dico_runs/dico_track1_reversal'; OUT = R / 'paper_analysis'; OUT.mkdir(exist_ok=True)
L = ['EQUIVALENCE', 'FORWARD_ENTAILMENT', 'BACKWARD_ENTAILMENT', 'NEGATIVE_OTHER']; REV = [0, 2, 1, 3]; NEG = 3
ref = pd.read_csv(H / 'SemEval-2027-Task-2-DiCo-NLI/final_data/dev/dico_nli_dev_track1_reference.csv')
ids = ref.instance_id.tolist(); gold = ref.label.map(L.index).to_numpy(); pos = {i: k for k, i in enumerate(ids)}
tw = np.array([pos.get(r, -1) if isinstance(r, str) else -1 for r in ref.reverse_pair_id])
pairs = sorted({tuple(sorted((i, int(t)))) for i, t in enumerate(tw) if t >= 0})
P1 = np.array([a for a, b in pairs]); P2 = np.array([b for a, b in pairs])
# cluster = reversible pair (both rows) or singleton row, for the bootstrap
cluster_of = np.arange(len(ids))
for a, b in pairs: cluster_of[b] = a
clusters = np.unique(cluster_of); members = {c: np.where(cluster_of == c)[0] for c in clusters}

def metrics(pred, rows=None):
    rows = np.arange(len(ids)) if rows is None else rows
    f1 = f1_score(gold[rows], pred[rows], labels=range(4), average='weighted', zero_division=0)
    inrows = np.isin(P1, rows)
    p1, p2 = pred[P1[inrows]], pred[P2[inrows]]
    soft = np.mean((p1 != NEG) & (p2 == np.array(REV)[p1]))
    hard = np.mean((p1 == gold[P1[inrows]]) & (p2 == gold[P2[inrows]]))
    return dict(weighted_f1=f1, soft_cons=soft, hard_cons=hard)

def load_npz_joint(path):
    z = np.load(path); assert list(z['instance_id']) == ids
    return (z['logp_ab'] + z['logp_ba'][:, REV]).argmax(1), z['logp_ab'].argmax(1)

base = R / 'deberta_v3_base_nli_reversal'; large = R / 'deberta_v3_large_nli_reversal'
final_joint, final_single = load_npz_joint(base / 'seed42/dev_logprobs.npz')
prev = pd.read_csv(H / 'dico_runs/DeBERTaV3Base_TwoStage_DiCoNLI/ensemble_exports/gcp_cejs_seed42/probabilities_bidirectional.csv').set_index('instance_id').loc[ids, ['p_' + l for l in L]].to_numpy().argmax(1)
systems = {'final_seed42_joint': final_joint, 'final_seed42_single': final_single, 'previous_best_twostage_cejs_seed42': prev}

# 1. check our metric implementation against the official scorer outputs
off = json.loads((base / 'final_scores_joint/scores.json').read_text())
m = metrics(final_joint)
assert all(abs(m[k] - off[k]) < 1e-9 for k in m), (m, {k: off[k] for k in m})
assert abs(metrics(prev)['weighted_f1'] - 0.838696) < 2e-6
summary = {k: metrics(v) for k, v in systems.items()}

# 2. significance: McNemar on row correctness + cluster bootstrap (pairs resampled together) for all three metrics
rng = np.random.default_rng(0); B = 5000
boot_rows = [np.concatenate([members[c] for c in rng.choice(clusters, len(clusters), replace=True)]) for _ in range(B)]
def compare(a, b):
    ca, cb = a == gold, b == gold; g_, l_ = int((ca & ~cb).sum()), int((~ca & cb).sum())
    out = dict(a_correct_b_wrong=g_, a_wrong_b_correct=l_, mcnemar_p=binomtest(g_, g_ + l_, 0.5).pvalue if g_ + l_ else 1.0)
    full_a, full_b = metrics(a), metrics(b)
    for k in full_a:
        d = np.array([metrics(a, r)[k] - metrics(b, r)[k] for r in boot_rows])
        out[f'delta_{k}'] = full_a[k] - full_b[k]; out[f'ci95_{k}'] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
        out[f'p_one_sided_{k}'] = float(np.mean(d <= 0))
    return out
sig = {'final_vs_previous_best': compare(final_joint, prev), 'final_joint_vs_final_single': compare(final_joint, final_single)}

# 3. per-class scores and confusion matrices
per_class = []
for name, pr in systems.items():
    p, r, f, s = precision_recall_fscore_support(gold, pr, labels=range(4), zero_division=0)
    for i, lab in enumerate(L): per_class.append(dict(system=name, label=lab, precision=p[i], recall=r[i], f1=f[i], support=int(s[i])))
    pd.DataFrame(confusion_matrix(gold, pr, labels=range(4)), index=L, columns=L).to_csv(OUT / f'confusion_{name}.csv')
pd.DataFrame(per_class).to_csv(OUT / 'per_class.csv', index=False)

# 4. consistency error breakdown on the 277 reversible pairs
def cons_breakdown(pr):
    p1, p2 = pr[P1], pr[P2]
    rev_ok = p2 == np.array(REV)[p1]
    return dict(pairs=len(P1), label_inconsistent=int((~rev_ok).sum()), consistent_but_neg=int((rev_ok & (p1 == NEG)).sum()),
                consistent_positive=int((rev_ok & (p1 != NEG)).sum()), both_correct=int(((p1 == gold[P1]) & (p2 == gold[P2])).sum()))
breakdown = {k: cons_breakdown(v) for k, v in systems.items()}

# 5. label distributions
train = pd.read_csv(H / 'SemEval-2027-Task-2-DiCo-NLI/final_data/train/dico_nli_train_track1_participant_labeled.csv')
dist = pd.DataFrame({'train': train.label.value_counts(), 'dev': ref.label.value_counts()}).loc[L]
dist.to_csv(OUT / 'label_distribution.csv')

# 6. selection-rule analysis on stage-1 histories (base run): epoch chosen by mean3 vs joint F1 vs single F1
sel = []
for s in [42, 43, 44, 45, 46]:
    h = pd.read_csv(base / f'seed{s}/history.csv'); h1 = h[h.stage == 1].reset_index(drop=True)
    for rule, col in [('mean of 3 (joint)', 'joint_mean3'), ('weighted F1 (joint)', 'joint_weighted_f1'), ('weighted F1 (single)', 'single_weighted_f1')]:
        e = h1.loc[h1[col].idxmax()]
        sel.append(dict(seed=s, rule=rule, epoch=int(e.epoch), joint_weighted_f1=e.joint_weighted_f1, joint_soft_cons=e.joint_soft_cons, joint_hard_cons=e.joint_hard_cons, joint_mean3=e.joint_mean3))
sel = pd.DataFrame(sel); sel.to_csv(OUT / 'selection_rule_stage1.csv', index=False)
sel_mean = sel.groupby('rule')[['epoch', 'joint_weighted_f1', 'joint_soft_cons', 'joint_hard_cons', 'joint_mean3']].mean()
sel_mean.to_csv(OUT / 'selection_rule_stage1_mean.csv')

# 7. training curves (stage 1, all base seeds): figure for the paper
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2), sharex=True)
for ax, (col, title) in zip(axes, [('joint_weighted_f1', 'Weighted F1'), ('joint_soft_cons', 'SoftCons'), ('joint_hard_cons', 'HardCons')]):
    for s in [42, 43, 44, 45, 46]:
        h = pd.read_csv(base / f'seed{s}/history.csv'); h1 = h[h.stage == 1]
        ax.plot(h1.epoch, h1[col], marker='o', ms=2.5, lw=1.4 if s == 42 else 0.8, color='#1f4e9c' if s == 42 else '#9a9a9a', label='seed 42' if s == 42 else None)
    ax.set_title(title, fontsize=9); ax.set_xlabel('epoch', fontsize=8); ax.tick_params(labelsize=7); ax.grid(alpha=0.3, lw=0.5)
axes[0].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(OUT / 'training_curves.pdf'); plt.close(fig)

# 8. a few error examples of the final model (dev text, for qualitative analysis)
wrong = np.where(final_joint != gold)[0]
ex = ref.iloc[wrong][['instance_id', 'text1', 'text2', 'label']].copy(); ex['predicted'] = [L[i] for i in final_joint[wrong]]
ex.to_csv(OUT / 'final_errors.csv', index=False)
err_types = ex.groupby(['label', 'predicted']).size().sort_values(ascending=False)
err_types.to_csv(OUT / 'final_error_types.csv')

res = dict(summary=summary, significance=sig, consistency_breakdown=breakdown, n_errors_final=int(len(wrong)))
(OUT / 'analysis.json').write_text(json.dumps(res, indent=2, default=float))
print(json.dumps(res, indent=1, default=lambda x: round(float(x), 4)))
print(pd.DataFrame(per_class).round(3).to_string(index=False))
print(dist.to_string()); print(sel_mean.round(4).to_string()); print(err_types.head(10).to_string())
print(ex.head(12).to_string(index=False))
