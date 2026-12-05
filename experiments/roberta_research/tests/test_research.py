import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ensemble import read_probabilities
from inference import COLUMNS, export
from prepare import audit_frame, text_keys


def examples():
    return pd.DataFrame({
        "instance_id": ["a", "b", "c"], "pair_id": ["p", "p", "q"],
        "text1": ["All Cars", "car", " unrelated"], "text2": ["car", "All Cars", "text"],
        "label": ["FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER"],
        "reverse_pair_id": ["b", "a", ""],
    })


def test_directional_export_and_alignment(tmp_path):
    probability = np.array([[.1, .7, .1, .1], [.4, .1, .4, .1], [.1, .1, .1, .7]])
    data = examples().drop(columns="label")
    export(data, probability, tmp_path)
    files = pd.read_csv(tmp_path / "joint.csv")
    assert list(files) == ["instance_id", "label"]
    assert files.label.tolist() == examples().label.tolist()
    path = tmp_path / "probabilities.csv"
    assert list(pd.read_csv(path)) == ["instance_id", *COLUMNS]
    np.testing.assert_allclose(read_probabilities(path, ["c", "b", "a"]), probability[::-1])
    with pytest.raises(ValueError, match="IDs differ"):
        read_probabilities(path, ["c", "b", "z"])


def test_audit_validates_reciprocity_and_normalizes_text(tmp_path):
    path = tmp_path / "input.csv"
    data = examples()
    data.to_csv(path, index=False)
    frame = audit_frame(path)
    assert text_keys(frame).iloc[0] == ("all cars", "car")
    assert text_keys(frame).iloc[1] == text_keys(frame).iloc[0]
    data.loc[0, "reverse_pair_id"] = "c"
    data.to_csv(path, index=False)
    with pytest.raises(ValueError, match="reciprocal"):
        audit_frame(path)


def test_negative_predictions_remain_candidates(tmp_path):
    probability = np.tile([.1, .1, .1, .7], (3, 1))
    export(examples().drop(columns="label"), probability, tmp_path)
    assert pd.read_csv(tmp_path / "joint.csv").label.tolist() == ["NEGATIVE_OTHER"] * 3


def test_official_negative_pair_eligibility(tmp_path):
    import json
    import os
    import subprocess

    organizer = os.environ.get("DICO_ORGANIZER")
    python = os.environ.get("DICO_SCORER_PYTHON")
    if not organizer or not python:
        pytest.skip("Set DICO_ORGANIZER and DICO_SCORER_PYTHON for scorer integration")
    data = examples()
    reference = tmp_path / "reference.csv"
    data.assign(text1_lang="en", text2_lang="en").to_csv(reference, index=False)
    export(data.drop(columns="label"), np.tile([.1, .1, .1, .7], (3, 1)), tmp_path)
    subprocess.run([python, "-m", "evaluation_functions", "--gold", str(reference),
                    "--predictions", str(tmp_path / "joint.csv"), "--output-dir", str(tmp_path)],
                   env={**os.environ, "PYTHONPATH": organizer}, check=True, capture_output=True)
    scores = json.loads((tmp_path / "scores.json").read_text())
    assert scores["soft_cons"] == scores["hard_cons"] == 0
    assert scores["consistency"]["reversible_pairs"] == 1
    assert scores["weighted_f1"] == pytest.approx(1 / 6)


def test_stack_feature_order_and_overlap():
    from stack import stack_features, verify_isolation

    first = np.eye(4)[[1, 0]]
    second = np.eye(4)[[3, 2]]
    np.testing.assert_array_equal(stack_features([first, second], "hard"), [[1, 3], [0, 2]])
    np.testing.assert_array_equal(stack_features([first, second], "one-hot"),
                                  np.concatenate([first, second], axis=1))
    meta = examples()
    other = meta.assign(instance_id=["x", "y", "z"], pair_id=["s", "s", "t"])
    with pytest.raises(ValueError, match="overlap"):
        verify_isolation(meta, other)


def test_consistency_losses_weight_positive_fraction():
    import torch

    from train import reversal_loss

    a = torch.tensor([[0., 4., 1., -2.], [0., 1., 0., 4.]], requires_grad=True)
    reverse = torch.tensor([[0., 1., 3., -1.]], requires_grad=True)
    batch = {"ya": torch.tensor([1, 3]), "yb": torch.tensor([2]),
             "pos_indices": torch.tensor([0])}
    for divergence in ("kl", "js"):
        total, ce, cons = reversal_loss(a, reverse, batch, torch.ones(4), .2, divergence)
        assert 0 < cons.item() < 1
        torch.testing.assert_close(total, ce + .2 * cons)
        _, _, one = reversal_loss(a[:1], reverse, {**batch, "ya": batch["ya"][:1]},
                                  torch.ones(4), .2, divergence)
        torch.testing.assert_close(cons, .5 * one)
        assert all(torch.isfinite(gradient).all()
                   for gradient in torch.autograd.grad(total, (a, reverse)))
    _, _, zero = reversal_loss(a[:1], a[:1, [0, 2, 1, 3]], {**batch, "ya": batch["ya"][:1]},
                               torch.ones(4), .2, "js")
    torch.testing.assert_close(zero, torch.tensor(0.), atol=1e-7, rtol=0)


def test_joint_supervision_blends_paired_ce_and_preserves_singletons():
    import torch
    from torch.nn import functional as f

    from train import reversal_loss

    original = torch.tensor([[0., 2., 0., 0.], [0., 1., 0., 3.]])
    flipped = torch.tensor([[0., 2., 0., 1.]])
    targets = torch.tensor([1, 3])
    batch = {"ya": targets, "yb": torch.tensor([2]), "pos_indices": torch.tensor([0])}
    weights = torch.ones(4)
    total, _, _ = reversal_loss(original, flipped, batch, weights, 1., "joint")
    joint = (original[:1] + flipped[:, [0, 2, 1, 3]]) / 2
    expected = f.cross_entropy(torch.cat([joint, original[1:]]), targets)
    torch.testing.assert_close(total, expected)


def test_negative_logit_offset_preserves_other_class_odds():
    from calibrate import adjust

    probability = np.array([[.1, .3, .2, .4]])
    np.testing.assert_allclose(adjust(probability, 0), probability)
    adjusted = adjust(probability, np.log(2))
    np.testing.assert_allclose(adjusted, np.array([[.1, .3, .2, .8]]) / 1.4)
