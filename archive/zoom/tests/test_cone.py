import numpy as np
import pytest

from src.bend import DIM, ORDER, PIECES, RANK, SIZE
from src.cone import MATRIX, TRIALS, bernstein, build, dot, load, price, radius, times


def case(n=4):
    rng = np.random.default_rng(42)
    b = np.stack([np.linalg.qr(rng.normal(size=(DIM, RANK)))[0].T for _ in range(n)]).astype("f")
    q = rng.normal(size=(n, PIECES, ORDER, RANK))
    q *= 0.06 ** np.arange(1, RANK + 1)
    q[..., 0] += 1.0
    err = np.full((*q.shape[:-1], 1), 1e-6)
    return b, np.concatenate([q, err], axis=-1)


@pytest.mark.parametrize("p,q", [(1, 1), (4, 6), (8, 7), (8, 8), (15, 29)])
def test_product(p, q):
    rng = np.random.default_rng(543)
    a = rng.standard_normal((10, p, 4))
    b = rng.standard_normal((10, q, 4))
    t = rng.random(200)
    left = bernstein(t, p) @ a
    right = bernstein(t, q) @ b
    actual = bernstein(t, p + q - 1) @ dot(a, b).T
    np.testing.assert_allclose(actual.T, (left * right).sum(-1), atol=1e-12)
    z = times(a[:, :, 0], b[:, :, 0])
    np.testing.assert_allclose(
        z @ bernstein(t, p + q - 1).T, left[:, :, 0] * right[:, :, 0], atol=1e-12
    )


@pytest.mark.parametrize("k,p", TRIALS)
def test_radii(k, p, tmp_path):
    b, q = case()
    z = build(b, q, k, p)
    f = tmp_path / "curve"
    z.save(f)
    copy = load(f, k, p)
    assert copy.size == len(q) * price(k, p) <= len(q) * SIZE
    for name in ("basis", "control", "panel"):
        np.testing.assert_array_equal(getattr(copy, name), getattr(z, name))
    t = np.linspace(0, 1, 153)
    c = copy.panel[..., :-1].reshape(-1, p, k).astype(float)
    fast = np.pad(bernstein(t, p) @ c, ((0, 0), (0, 0), (0, RANK - k)))
    h = q.transpose(1, 0, 2, 3).reshape(-1, ORDER, RANK + 1)
    true = bernstein(t, ORDER) @ h[:, :, :RANK]
    true /= np.linalg.norm(true, axis=-1, keepdims=True)
    actual = np.linalg.norm(true - fast, axis=-1).max(1)
    allowance = copy.panel[..., -1].ravel()
    assert np.all(actual <= allowance)
    assert np.max(allowance) < 0.1


def test_bad_direction():
    a = np.ones((2, 8, 2))
    w = np.ones((2, 8)) * 1e-6
    c = -np.ones((2, 4, 2))
    assert np.all(radius(a, w, c) >= 4)
    a[1] = 0.0
    assert np.all(radius(a, w, -c)[1:] >= 4)


def test_matching_direction():
    a = np.ones((2, 8, 2)) * np.linspace(0.1, 2, 8)[None, :, None]
    w = np.ones((2, 8)) * 1e-8
    c = np.ones((2, 4, 2)) / np.sqrt(2)
    y = radius(a, w, c)
    assert (y < 0.0002).all() and (y >= MATRIX).all()
