import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import RobertaConfig
from transformers.modeling_outputs import SequenceClassifierOutput

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hard_negative_augmentation import candidates, materialize, normalized_pair
from metrics import I2L, L2I, LABELS, REV
from negative_error_analysis import analyze
from negative_objectives import HierarchicalRoberta, compose, item_objective, load_classifier
from negative_threshold import check_isolation, threshold_labels
from official_outputs import PROB_COLUMNS, read_probabilities, write_predictions
from train_roberta_kl import load_data, parse_args, symmetric_kl


def examples():
    return pd.DataFrame({
        'instance_id': ['a', 'b', 'c'], 'pair_id': ['p', 'p', 'n'],
        'text1': ['John can run', 'John can move', 'a tree'],
        'text2': ['John can move', 'John can run', 'a city'],
        'label': [LABELS[1], LABELS[2], LABELS[3]], 'reverse_pair_id': ['b', 'a', ''],
        'text1_lang': ['en'] * 3, 'text2_lang': ['en'] * 3,
    })


def test_mapping_and_group_validation(tmp_path):
    assert [I2L[L2I[label]] for label in LABELS] == LABELS
    assert [REV[i] for i in REV] == list(range(4))
    path = tmp_path / 'data.csv'
    frame = examples()
    frame.to_csv(path, index=False)
    assert load_data(path, 'fixture').labels.tolist() == [1, 2, 3]
    frame.loc[1, 'text2'] = 'wrong reverse'
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match='directional pair'):
        load_data(path, 'fixture')


def test_review_gate_and_candidate_integrity():
    train = examples()
    pool = candidates(train, 42)
    assert pool.equals(candidates(train, 42))
    keys = [normalized_pair(a, b) for a, b in zip(pool.text1, pool.text2)]
    assert len(set(keys)) == len(pool)
    assert len(pool) > 0
    with pytest.raises(ValueError, match='approved unique'):
        materialize(train, pool, 1, 42)
    reviewed = pool.iloc[:1].assign(review_label=LABELS[-1], reviewer='test')
    final = materialize(train, reviewed, 1, 42)
    assert len(final) == len(train) + 1
    assert final.iloc[-1].label == LABELS[-1]
    assert final.iloc[-1].instance_id == final.iloc[-1].pair_id
    with pytest.raises(ValueError, match='transformation'):
        materialize(train, reviewed.assign(text2='tampered'), 1, 42)
    with pytest.raises(ValueError, match='unique candidate'):
        materialize(train, pd.concat([reviewed, reviewed]), 2, 42)
    with pytest.raises(ValueError, match='reviewer'):
        materialize(train, reviewed.assign(reviewer=''), 1, 42)


def test_hierarchical_reload_and_negative_does_not_train_directional(tmp_path):
    config = RobertaConfig(vocab_size=12, hidden_size=12, intermediate_size=24,
                           num_hidden_layers=1, num_attention_heads=2, num_labels=4,
                           id2label=I2L, label2id=L2I, dico_classifier_type='hierarchical')
    model = HierarchicalRoberta(config).eval()
    tokens = torch.tensor([[0, 5, 2]])
    output = model(input_ids=tokens)
    torch.testing.assert_close(output.logits.exp().sum(-1), torch.ones(1))
    item_objective(output, torch.tensor([3]), torch.ones(4), 0., 0., 1.).sum().backward()
    assert torch.count_nonzero(model.directional_head.out_proj.weight.grad) == 0
    assert torch.count_nonzero(model.binary_head.out_proj.bias.grad) > 0
    model.save_pretrained(tmp_path)
    loaded = load_classifier(tmp_path, config).eval()
    torch.testing.assert_close(loaded(input_ids=tokens).logits, output.logits)
    composed = compose(torch.tensor([[1000., -1000.]]), torch.tensor([[1000., 0., -1000.]]))
    torch.testing.assert_close(composed.exp().sum(-1), torch.ones(1))


def test_focal_ce_and_kl_are_finite():
    logits = torch.tensor([[1000., -1000., 0., 1.], [-1000., 1000., 0., 1.]],
                          requires_grad=True)
    labels = torch.tensor([0, 3])
    output = SequenceClassifierOutput(logits=logits)
    ce = item_objective(output, labels, torch.ones(4), 0., 0., 1.)
    torch.testing.assert_close(ce, torch.nn.functional.cross_entropy(logits, labels, reduction='none'))
    focal = item_objective(output, labels, torch.ones(4), .5, 0., 1.).sum()
    loss = focal + symmetric_kl(logits, logits[:, REV])
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert torch.isfinite(item_objective(output, labels, torch.ones(4), 0., .1, 1.)).all()


def test_cli_and_threshold():
    assert parse_args([]).classifier_type == 'standard'
    args = parse_args(['--classifier-type', 'hierarchical', '--hierarchical-weight', '.6'])
    assert args.hierarchical_weight == .6
    with pytest.raises(SystemExit):
        parse_args(['--focal-gamma', '2', '--label-smoothing', '.1'])
    probability = np.array([[.4, .1, .1, .4], [.1, .55, .2, .15]])
    assert threshold_labels(probability, .4).tolist() == [LABELS[-1], LABELS[1]]
    assert threshold_labels(probability, .41).tolist() == [LABELS[0], LABELS[1]]
    with pytest.raises(ValueError, match='overlaps'):
        check_isolation({'ids': ['a']}, {'ids': ['a']})


def test_outputs_and_organizer_integration(tmp_path):
    frame = examples()
    matrix = np.array([[.1, .1, .1, .7], [.1, .1, .1, .7], [.1, .7, .1, .1]])
    reference = tmp_path / 'ref.csv'
    frame.to_csv(reference, index=False)
    prediction = write_predictions(tmp_path, frame.instance_id, matrix)
    assert list(prediction.columns) == ['instance_id', 'label']
    assert list(pd.read_csv(tmp_path / 'probabilities.csv')) == ['instance_id', *PROB_COLUMNS]
    _, aligned = read_probabilities(tmp_path / 'probabilities.csv', ['b', 'a', 'c'])
    np.testing.assert_equal(aligned, matrix[[1, 0, 2]])
    organizer = os.getenv('DICO_ORGANIZER')
    if not organizer:
        pytest.skip('Set DICO_ORGANIZER to run the official integration')
    result = tmp_path / 'analysis'
    scores = analyze(reference, tmp_path / 'predictions.csv', Path(organizer), result,
                     tmp_path / 'probabilities.csv', [tmp_path / 'predictions.csv'], True)
    assert scores['soft_cons'] == scores['hard_cons'] == 0
    assert scores['reversible_pairs'] == 1
    assert scores['negative_false_positive'] == 2 and scores['negative_false_negative'] == 1
    for name in ['classification_report', 'confusion_matrix', 'negative_as_entailment',
                 'positive_as_negative', 'incorrect_predictions', 'disagreements']:
        assert (result / f'{name}.csv').is_file()
