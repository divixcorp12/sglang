from itertools import combinations

import pytest
import torch

from sglang.srt.calibration.razor_hope.oracle import (
    alternatives, coefficients, losses, normalize, rank, solve,
)


def test_bias_cutoff_and_mask():
    x = torch.zeros(2, 10)
    keep = torch.ones(10, dtype=torch.bool)
    keep[0] = False
    bias = torch.zeros(10)
    ids, scores = rank(x, bias, torch.arange(10), torch.tensor([False, True]), keep)
    assert ids.tolist() == [list(range(1, 9)), list(range(9, 1, -1))]
    assert torch.allclose(normalize(scores[:, :6]), torch.full((2, 6), .25))
    assert torch.isfinite(normalize(torch.zeros_like(scores))).all()
    keep[:3] = False
    with pytest.raises(ValueError):
        rank(x, bias, bias, torch.zeros(2, dtype=torch.bool), keep)


@pytest.mark.parametrize("parent", [False, True])
def test_every_pair(parent):
    torch.manual_seed(7)
    x = torch.randn(11, 12)
    v = torch.randn(11, 12, 13)
    bias = torch.randn(12)
    image = torch.zeros(11, dtype=torch.bool)
    keep = torch.ones(12, dtype=torch.bool)
    rows = torch.arange(11)[:, None]

    def replay(mask):
        ids, s = rank(x, bias, bias, image, mask, width=6)
        return (normalize(s).double().unsqueeze(-1) * v[rows, ids].double()).sum(1)

    teacher = replay(keep)
    keep[1] = not parent
    ids, s = rank(x, bias, bias, image, keep)
    sparse = alternatives(s)[2]
    vectors = v[rows, ids]
    target = teacher if parent else None
    direct = losses(vectors, sparse, target)
    torch.testing.assert_close(losses(vectors, sparse, target, True), direct, atol=5e-6, rtol=1e-5)
    base, a, b, n, pairs = coefficients(ids, direct, 12)
    assert n.sum() == 66 and pairs.sum() == 462
    assert b.equal(b.T) and not b.diag().any()
    for i, j in combinations(keep.nonzero().flatten().tolist(), 2):
        candidate = keep.clone()
        candidate[[i, j]] = False
        observed = (replay(candidate) - teacher).square().sum()
        torch.testing.assert_close(base + a[i] + a[j] + b[i, j], observed, atol=1e-5, rtol=1e-5)


def test_signed_interaction_and_protection():
    a = torch.tensor([[1., 2., 3., 0.]])
    b = torch.zeros(1, 4, 4)
    b[0, 0, 2] = b[0, 2, 0] = -2
    chosen, value = solve(torch.zeros(1), a, b, torch.ones(1), torch.ones(1),
                          torch.tensor([False, False, False, True]), 2)
    assert chosen == [0, 2] and value.item() == 2
