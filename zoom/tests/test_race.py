from itertools import permutations

import numpy as np
import pytest

from src.race import loss, negatives, nominees, survival


@pytest.mark.parametrize("seed", range(30))
def test_preserve_and_choose(seed):
    rng = np.random.default_rng(seed)
    scores = rng.integers(7, size=(5, 512))
    for p, w in [(0, 0), (0, 15), (3, 3), (32, 96), (20, 512)]:
        actual = nominees(scores, p, w)
        for x, v in zip(scores, actual, strict=True):
            rank = sorted(range(len(x)), key=lambda j: -x[j])
            selected = set(range(p)) | set([j for j in rank if j >= p][: w - p])
            assert v.tolist() == [i for i in rank if i in selected]
    positive = scores[0] == 2
    neg = negatives(scores[0], positive, rng)
    assert len(set(neg)) == 7 and not positive[neg].any()


def orders(z, cost, p, scales):
    """Direct sum over entire permutations, including irrelevant suffix."""
    import torch

    ix = torch.tensor(list(permutations(range(z.shape[1]))))
    r = z[:, ix].exp()
    denom = r.flip(2).cumsum(2).flip(2)
    prob = (r / denom).prod(2)
    lengths = cost[:, ix].cumsum(2)
    finish = lengths.gather(2, ix.argsort(1)[None, :, :p].expand(len(z), -1, -1))
    value = torch.cat([finish.amax(2, keepdim=True), finish], dim=2)
    return (
        prob[:, :, None, None] * (-value[:, :, None, :] / scales[None, None, :, None]).exp()
    ).sum(1)


@pytest.mark.parametrize("n,p", [(n, p) for n in range(1, 7) for p in range(1, min(4, n) + 1)])
@pytest.mark.parametrize("seed", range(4))
def test_gradients(n, p, seed):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(seed)
    z = torch.tensor(rng.normal(size=(2, n)) * (0 if seed == 2 else 4), requires_grad=True)
    words = torch.tensor(rng.uniform(1, 450, (2, n)), requires_grad=True)
    b = torch.tensor([100.0, 250.0, 1500.0], dtype=torch.float64)
    expected = orders(z, words, p, b)
    actual = survival(z, words, p, b)
    np.testing.assert_allclose(actual.detach(), expected[:, :, 0].detach(), rtol=3e-13)
    individual = survival(z, words, p, b, True)
    np.testing.assert_allclose(individual.detach(), expected[:, :, 1:].detach(), rtol=3e-13)
    g = torch.autograd.grad((actual.sum() + individual.sum()), (z, words))
    h = torch.autograd.grad(expected.sum(), (z, words))
    for a, c in zip(g, h, strict=True):
        np.testing.assert_allclose(a, c, rtol=1e-8, atol=6e-14)
    # Both tied and naturally ordered groups have a common-shift null direction.
    np.testing.assert_allclose(g[0].sum(1), 0, atol=1e-13)
    if n == p:
        return
    eps = 1e-5
    change = torch.tensor(rng.normal(size=z.shape)) * eps

    def obj(u):
        return loss(u, words, p, "survival").sum()

    derivative = torch.autograd.grad(obj(z), z)[0]
    fd = (obj(z + change) - obj(z - change)).item() / (2 * eps)
    pred = (derivative * change).sum().item() / eps
    assert abs(pred - fd) < 5e-8


def test_strong_discount_and_input_checks():
    torch = pytest.importorskip("torch")
    z = torch.tensor([[3.0, 0.0, 1.0]], requires_grad=True)
    u = loss(z, torch.full_like(z, 1e8), 2, "survival")
    assert torch.isfinite(u).all()
    assert torch.isfinite(torch.autograd.grad(u.sum(), z)[0]).all()
    for c, k in [(3.0, 0), (0.0, 1), (-1.0, 1), (np.nan, 2), (4.0, 4)]:
        with pytest.raises(ValueError):
            survival(z, torch.full_like(z, c), k, [1])
    with pytest.raises(ValueError):
        survival(z, torch.ones_like(z), 1, [0])
    with pytest.raises(ValueError):
        nominees([[1, 2]], 2, 1)
    with pytest.raises(ValueError):
        loss(z, torch.ones_like(z), 1, "anything")
