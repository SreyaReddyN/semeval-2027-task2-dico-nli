"""Pure-Python official-style DiCo-NLI metric calculations.

SoftCons and HardCons exclude NEGATIVE_OTHER; Weighted F1 includes it.
Verify against the organizers' scorer before official submission.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

LABELS = ['EQUIVALENCE', 'FORWARD_ENTAILMENT', 'BACKWARD_ENTAILMENT', 'NEGATIVE_OTHER']
L2I = {v: i for i, v in enumerate(LABELS)}
I2L = {i: v for v, i in L2I.items()}
REV = [0, 2, 1, 3]
POSITIVE = set(LABELS[:3])


def score_predictions(gold, pred):
    """Compute supplied item-level and pair-level metrics. No gold labels in SoftCons."""
    p = pred[['instance_id', 'label']].copy()
    if p.instance_id.duplicated().any() or set(p.label) - set(L2I):
        raise ValueError('Duplicate prediction IDs or unknown prediction labels')
    if set(p.instance_id) != set(gold.instance_id) or len(p) != len(gold):
        raise ValueError('Predictions must contain exactly one row for every gold instance_id')
    merged = gold[['instance_id', 'pair_id', 'label']].merge(
        p.rename(columns={'label': 'prediction'}), on='instance_id', validate='one_to_one')
    metrics = {
        'weighted_f1': float(f1_score(merged.label, merged.prediction, labels=LABELS, average='weighted', zero_division=0)),
        'macro_f1': float(f1_score(merged.label, merged.prediction, labels=LABELS, average='macro', zero_division=0)),
        'accuracy': float(accuracy_score(merged.label, merged.prediction)),
    }
    soft, hard, errors = [], [], []
    for pid, g in merged.groupby('pair_id', sort=False):
        if len(g) == 1 and g.iloc[0].label == 'NEGATIVE_OTHER':
            continue
        if len(g) != 2 or any(x not in POSITIVE for x in g.label):
            raise ValueError(f'{pid}: invalid reversible evaluation group')
        a, b = g.iloc[0], g.iloc[1]
        consistent = a.prediction == I2L[REV[L2I[b.prediction]]]
        both_correct = a.prediction == a.label and b.prediction == b.label
        soft.append(int(consistent))
        hard.append(int(both_correct))
        if not both_correct and len(errors) < 30:
            errors.append({'pair_id': str(pid), 'gold': [a.label, b.label], 'predicted': [a.prediction, b.prediction], 'soft_consistent': bool(consistent)})
    metrics.update(soft_cons=float(np.mean(soft)) if soft else None,
                   hard_cons=float(np.mean(hard)) if hard else None,
                   reversible_pairs=len(soft), total_items=len(merged))
    return metrics, errors

