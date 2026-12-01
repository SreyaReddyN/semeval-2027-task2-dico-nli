import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from train_roberta_kl import symmetric_kl, calculate_loss


def test_symmetric_kl_perfectly_aligned():
    a = torch.tensor([[3., 1., -2., 0.]])
    assert abs(symmetric_kl(a, a).item()) < 1e-6


def test_symmetric_kl_detects_disagreement():
    a = torch.tensor([[4., 0., 0., 0.]])
    b = torch.tensor([[0., 4., 0., 0.]])
    assert symmetric_kl(a, b).item() > 1


def test_negative_singleton_is_not_paired_and_has_no_kl():
    logits = torch.tensor([[1., 0., 0., 2.]])
    loss, ce, cons = calculate_loss(logits, None, torch.tensor([3]),
                                   torch.tensor([], dtype=torch.long),
                                   torch.tensor([], dtype=torch.long),
                                   torch.tensor([1., 1., 1., 1.5]), 0.5)
    assert torch.allclose(loss, ce)
    assert cons.item() == 0


def test_reversal_aligned_kl_is_zero():
    a = torch.tensor([[0., 3., 1., -2.]])
    b = torch.tensor([[0., 1., 3., -2.]])
    loss, ce, cons = calculate_loss(a, b, torch.tensor([1]),
                                   torch.tensor([2]), torch.tensor([0]),
                                   torch.ones(4), 0.5)
    assert cons.item() < 1e-6
    assert torch.allclose(loss, ce, atol=1e-6)


def test_pair_dataset_handles_singleton_negative_without_reverse():
    import pandas as pd
    from train_roberta_kl import PairDataset

    class MockTokenizer:
        def __call__(self, a, b, **kwargs):
            return {'input_ids': [1, 2, 3]}

    df = pd.DataFrame([
        {'instance_id': 'x__original', 'pair_id': 'x', 'text1': 'A', 'text2': 'B', 'labels': 1},
        {'instance_id': 'x__flipped', 'pair_id': 'x', 'text1': 'B', 'text2': 'A', 'labels': 2},
        {'instance_id': 'n__original', 'pair_id': 'n', 'text1': 'C', 'text2': 'D', 'labels': 3},
    ])
    ds = PairDataset(df, MockTokenizer(), 128)
    assert len(ds) == 2
    assert ds[0]['reversible'] is True
    assert ds[1]['reversible'] is False
    assert ds[1]['b'] is None
