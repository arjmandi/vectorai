from itertools import product
from math import comb

import numpy as np
import pytest

from src.discount_curve import discounts
from src.flip_price import crossing
from src.review_gradient import diagonal, evaluate


def utility(p, a, b, vis, k):
    n = len(p) - 1
    # Probability of these observations and mark i, with the last row denoting no mark.
    joint = p[:, None]
    for j in np.flatnonzero(vis):
        law = np.repeat(a[j][None], n + 1, axis=0)
        law[j] = b[j]
        joint = (joint[..., None] * law[:, None]).reshape(n + 1, -1)
    return (np.sort(joint[:-1], axis=0)[::-1][:k].sum(1) * discounts(k)[:n]).sum()


@pytest.mark.parametrize("seed", range(80))
def test_direct_value_even_with_singular_support(seed):
    rng = np.random.default_rng(seed)
    n = 1 + seed % 6
    m = 1 + int(rng.integers(3))
    k = 1 + int(rng.integers(8))
    a, b = rng.integers(0, 4, (2, n, m)).astype(float)
    a[:, 0] += 1
    b[:, -1] += 1
    a /= a.sum(1, keepdims=True)
    b /= b.sum(1, keepdims=True)
    p = rng.integers(0, 4, n + 1).astype(float)
    p[-1] += 1
    p /= p.sum()
    vis = np.asarray(list(product([False, True], repeat=n)))
    vals = np.array([utility(p, a, b, s, k) for s in vis])
    z = crossing(p[None], a, b, k)[0]
    x = rng.random(n)
    x[: seed % 3] = seed % 2
    g = crossing(p[None], a, b, k, at=x)[0]
    for j in range(n):
        low = vis[~vis[:, j]]
        delta = vals[vis[:, j]] - vals[~vis[:, j]]
        prob = np.where(low, x, 1 - x)
        prob[:, j] = 1
        exact = sum(
            val / (n * comb(n - 1, int(t))) for val, t in zip(delta, low.sum(1), strict=True)
        )
        assert abs(z[j] - exact) < 2e-13
        assert abs(g[j] - delta @ prob.prod(1)) < 2e-13
    assert abs(z.sum() - (vals[-1] - vals[0])) < 5e-13


@pytest.mark.parametrize("seed", range(55))
def test_against_multilinear_sweep(seed):
    rng = np.random.default_rng(seed)
    m = seed % 33 + 1
    bins = 2 + seed % 16
    p = rng.dirichlet(np.ones(m + 1), size=3)
    a, b = rng.dirichlet(np.full(bins, 0.12), size=(2, 3, m))
    k = seed % 13 + 1
    x = rng.random(m)
    y = crossing(p, a, b, k)
    np.testing.assert_allclose(y, diagonal(p, a, b, k=k), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(
        crossing(p, a, b, k, at=x), evaluate(p, a, b, x[None], k)[1][:, 0], rtol=0.0, atol=1e-12
    )
    perm = rng.permutation(m)
    np.testing.assert_allclose(
        crossing(p[:, np.r_[perm, m]], a[:, perm], b[:, perm], k), y[:, perm], rtol=0.0, atol=1e-12
    )


@pytest.mark.parametrize("width", [1, 2, 3, 7, 9, 10, 11, 16, 24, 32, 63, 64, 100, 160])
@pytest.mark.parametrize("k", [1, 10, 32])
def test_uniform_mark_identity(width, k):
    p = np.full((2, width + 1), 1 / (width + 1))
    p[1, :width] = 0
    p[1, width] = 1
    a = np.array([1.0, 0.0])
    b = 1 - a
    z = crossing(p, a, b, k)
    prior = discounts(k)[:width].sum() / (width + 1)
    final = width / (width + 1)
    np.testing.assert_allclose(z[0], (final - prior) / width, atol=1e-14)
    np.testing.assert_array_equal(z[1], 0.0)
    np.testing.assert_allclose(crossing(p, a, a, k), 0.0, atol=1e-14)


@pytest.mark.parametrize("width", [1, 10, 16, 32, 160])
def test_rare_and_tied_crossings(width):
    p = np.full((1, width + 1), 1 / (width + 1))
    a = np.array([1 - 1e-16, 1e-16, 0.0])
    b = np.array([0.0, 0.75, 0.25])
    z = crossing(p, a, b, 5)[0]
    assert np.ptp(z) < 1e-14
    assert (z >= -1e-13).all()
    assert abs(z.sum() - (width - discounts(5)[:width].sum()) / (width + 1)) < 1e-12


@pytest.mark.parametrize("wrong", [[1.01, 0.0], [1, 1, 1], [0.0, -1e-40], [], [0.2, np.nan]])
def test_bad_input(wrong):
    with pytest.raises(ValueError):
        crossing([[0.1, 0.2, 0.7]], [1], [1], at=wrong)
    with pytest.raises(ValueError):
        crossing(np.full((1, 162), 1 / 162), [1], [1])
