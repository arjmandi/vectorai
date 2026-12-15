import numpy as np
import pytest
import torch

from src.edge_reader import Packed
from src.occlusion_field import geometry, moments, pool, restrictions, shared


@pytest.mark.parametrize("seed", range(16))
def test_law(seed):
    rng = np.random.default_rng(seed)
    q = torch.as_tensor(rng.normal(size=(4, 7, 30)))
    a = q.softmax(dim=-1)
    v = torch.as_tensor(rng.normal(size=(4, 30, 8)))
    part = [(1, 3), (3, 16), (16, 28)]
    base = a @ v
    result = moments(a, v, part)
    for k, (i, j) in enumerate(part):
        b = a.clone()
        b[:, :, i:j] = 0
        actual = (b / b.sum(-1, keepdim=True)) @ v
        p, d, z = restrictions(a, v, i, j)
        torch.testing.assert_close(actual - base, z, atol=2e-15, rtol=1e-14)
        torch.testing.assert_close(d, z * (1 - p))
        ratio = z.norm(dim=-1) / base.norm(dim=-1)
        torch.testing.assert_close(ratio, result[k, :, :, 2])
        for stage in (0.1, 0.5, 0.75, 0.9):
            c = a.clone()
            c[:, :, i:j] *= 1 - stage
            new = (c / c.sum(-1, keepdim=True)) @ v
            torch.testing.assert_close(new - base, stage * d / (1 - stage * p))


def test_mass_and_direction():
    a = torch.tensor([[[0.25, 0.5, 0.25]]], dtype=torch.double)
    v = torch.tensor([[[1.0], [2.0], [3.0]]], dtype=torch.double)
    p, d, z = restrictions(a, v, 1, 2)
    assert p.item() == 0.5 and z.item() == 0 and d.item() == 0
    a = torch.tensor([[[1e-19, 1, 2e-19]]], dtype=torch.double)
    x = restrictions(a, v, 1, 2)[2]
    assert x.item() == pytest.approx(1 / 3)
    assert moments(a, v, [(1, 2)])[0, 0, 0, 2].item() == pytest.approx(1 / 6)
    with pytest.raises(ArithmeticError):
        restrictions(torch.tensor([[[0.0, 1.0, 0.0]]], dtype=torch.double), v, 1, 2)


def test_geometry():
    block = Packed(
        tuple(range(10)), ((1,), (2, 4), (), (5,), (8,)), (-1, 0, 0, 0, 1, 1, 2, 2, 2, -1), 10
    )
    ids, parts, idx, groups = geometry(block)
    assert ids.tolist() == [0, 1, 2]
    assert parts == ((1, 4), (4, 6), (6, 9))
    assert idx.tolist() == [1, 2, 4, 5, 8]
    assert groups[:, 1, 1].tolist() == [0, 1, 0.5]
    assert groups[:, 0, 0].tolist() == [0, 1, 1]
    assert groups[:, 2].sum() == 0
    vals = torch.randn(3, 5, 5, 4, dtype=torch.double)
    out = pool(vals, groups)
    assert out.shape == (3, 5, 4, 2)
    assert (out[:, 2] == 0).all()
    torch.testing.assert_close(out[0, 1, :, 0], vals[0, :, 2, :].mean(0).float())
    torch.testing.assert_close(out[2, 1, :, 0], vals[2, :, 1:3, :].mean((0, 1)).float())


def test_focus():
    raw = torch.ones((3, 4, 7))
    n = shared(raw, np.array([-1, 0, 0, 1, 1, 1, -1]))
    assert n.shape == (2, 6)
    np.testing.assert_allclose(n, np.array([[2] * 6, [3] * 6]) / (7 + 1e-5), atol=1e-6)
