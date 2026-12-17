import numpy as np
import pytest
import torch

from src.magnolia import Job, batch, quadrature
from src.magnolia_device import edge, heads, merge


@pytest.mark.parametrize("scale", [0.0, 0.125, 0.5, 1.0])
def test_local_layers(scale):
    rng = torch.Generator().manual_seed(421)
    raw = torch.randn(2, 6, 9, 13, generator=rng, dtype=torch.float64)
    t = torch.full((2, 1, 1, 13), scale, dtype=torch.float64, requires_grad=True)
    h = torch.randn(2, 6, 13, 5, generator=rng, dtype=torch.float64)
    p = (t * raw).softmax(-1)
    paid = p * t
    y = torch.sin(paid @ h).sum()
    g, d = torch.autograd.grad(y, (t, paid))
    k, v = edge(raw, p, t, d)
    assert torch.allclose((k + v).sum((1, 2), keepdim=True), g, rtol=1.0e-11, atol=1.0e-11)
    if not scale:
        assert torch.count_nonzero(k) == 0


def test_position_integration():
    for m in (1, 2, 3, 8, 24):
        q = quadrature(m)
        for k in range(2 * m):
            assert abs(sum(w * t**k for t, w in q) - 1 / (1 + k)) < 1e-12
    a = torch.arange(3 * 5 * 384).reshape(3, 5, 384)
    assert torch.equal(merge(heads(a)), a)


def test_alignment():
    x = Job(
        0,
        5,
        8,
        [3, 4, 5, 2, 8, 1],
        [9, 1],
        np.asarray([1, 2, 3, 4]),
        np.asarray([0, 1, 1, 2]),
        0,
        0,
        0,
    )
    a = x.compact(np.arange(6)[:, None])
    assert np.array_equal(a[:, 0], [1, 5, 4])
    with pytest.raises(ValueError):
        x.compact(a)
    src, q = batch([x, x])
    assert src.shape == (2, 6) and q.tolist() == [[9, 1], [9, 1]]
