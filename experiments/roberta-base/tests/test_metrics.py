"""Small deterministic examples for DiCo-NLI scoring semantics."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metrics import score_predictions


def gold_frame():
    # p1: reversible directional pair. p2: reversible equivalent pair.
    # n: one-direction NEGATIVE_OTHER (included in F1, excluded in consistency).
    return pd.DataFrame({
        'instance_id': ['p1a', 'p1b', 'p2a', 'p2b', 'neg'],
        'pair_id': ['p1', 'p1', 'p2', 'p2', 'n'],
        'label': ['FORWARD_ENTAILMENT', 'BACKWARD_ENTAILMENT',
                  'EQUIVALENCE', 'EQUIVALENCE', 'NEGATIVE_OTHER'],
    })


def test_perfect_scores():
    gold = gold_frame()
    result, _ = score_predictions(gold, gold[['instance_id', 'label']])
    assert result['weighted_f1'] == 1
    assert result['soft_cons'] == 1
    assert result['hard_cons'] == 1
    assert result['reversible_pairs'] == 2
    assert result['total_items'] == 5


def test_soft_consistency_without_correctness():
    gold = gold_frame()
    predictions = gold[['instance_id', 'label']].copy()
    predictions.loc[predictions.instance_id.isin(['p1a', 'p1b']), 'label'] = 'EQUIVALENCE'
    result, _ = score_predictions(gold, predictions)
    assert result['soft_cons'] == 1
    assert result['hard_cons'] == 0.5


def test_inconsistent_predictions_penalized():
    gold = gold_frame()
    predictions = gold[['instance_id', 'label']].copy()
    predictions.loc[predictions.instance_id == 'p1b', 'label'] = 'FORWARD_ENTAILMENT'
    result, _ = score_predictions(gold, predictions)
    assert result['soft_cons'] == 0.5
    assert result['hard_cons'] == 0.5


def test_negative_only_affects_weighted_f1():
    gold = gold_frame()
    predictions = gold[['instance_id', 'label']].copy()
    predictions.loc[predictions.instance_id == 'neg', 'label'] = 'EQUIVALENCE'
    result, _ = score_predictions(gold, predictions)
    assert result['weighted_f1'] < 1
    assert result['soft_cons'] == result['hard_cons'] == 1


def test_missing_prediction_fails():
    gold = gold_frame()
    with pytest.raises(ValueError, match='exactly one'):
        score_predictions(gold, gold[['instance_id', 'label']].iloc[:-1])
