from itertools import permutations

import numpy as np
import pytest
from scipy.special import softmax

from src.package_kernel import kernel
from src.package_orders import catalogue, complete, hypotheses, law, restricted, solve


def data(seed, n=2, m=6):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, m))
    y = rng.normal(size=(n, m, m))
    return x, (y + y.transpose(0, 2, 1)) * 0.5


@pytest.mark.parametrize("seed", range(19))
def test_law(seed):
    x, y = data(seed)
    dist = law(x, y, alpha=0.72, temp=0.84)
    t = np.zeros_like(x)
    a = np.zeros_like(x)
    for h in range(1, 5):
        val = hypotheses(x, y, 0.72, 0.84, h)
        for group, p in zip(catalogue(x.shape[1], h)[0], softmax(val, axis=1).T, strict=True):
            t[:, group] += p[:, None] / 4
            a[:, group] += p[:, None] / (4 * h)
    np.testing.assert_allclose(dist.marked, t, atol=1.0e-10)
    np.testing.assert_allclose(dist.fractional, a, atol=1.0e-10)
    np.testing.assert_allclose(dist.marked.sum(1), 2.5)


@pytest.mark.parametrize("seed", range(29))
def test_exact_order_versus_permutations(seed):
    x, y = data(seed, n=1, m=6)
    d = law(x, y, 0.6, 1.0)
    rate = seed % 5 * 0.25
    rng = np.random.default_rng(seed)
    u = 6
    cols = np.arange(u)[None]
    weights = np.r_[0, rng.integers(0, 4, u)]
    mask, mass = restricted(x, y, cols, d, 0.6, 1.0, rate)
    names = np.array(list(permutations(range(u))))
    truth = complete(mask, np.broadcast_to(mass, (len(names), len(mask))), names)
    p = solve(x, y, d, 0.6, 1.0, cols, rate, weights=weights)
    value = complete(mask, mass, p.selected)
    np.testing.assert_allclose(value, p.achieved, atol=1.0e-12)
    np.testing.assert_allclose(p.best[0], truth.max(0), atol=1.0e-12)
    np.testing.assert_allclose(p.best, p.upper)
    assert np.max(truth @ weights) == pytest.approx(float((value @ weights)[0]), abs=1.0e-12)
    price = complete(mask, mass, p.continuous)
    np.testing.assert_allclose(price[p.levels], p.best[p.levels], atol=1.0e-12)
    for lam in np.linspace(0.0, 0.8, 17):
        best = (truth - lam * np.arange(u + 1)).max()
        assert best == pytest.approx((price - lam * np.arange(u + 1)).max(), abs=1.0e-10)


@pytest.mark.parametrize("seed", range(35))
def test_omission_bound(seed):
    x, y = data(seed, n=3, m=8)
    d = law(x, y, 0.5, 1.3)
    r = (seed % 3) / 2
    exact = solve(x, y, d, 0.5, 1.3, np.broadcast_to(np.arange(8), x.shape), r)
    columns = np.argsort(-d.marked, axis=1)[:, :5]
    limited = solve(x, y, d, 0.5, 1.3, columns, r)
    assert (limited.best <= exact.best[:, :6] + 1.0e-11).all()
    assert (limited.upper >= exact.best[:, :6] - 1.0e-11).all()
    assert (limited.retained <= 1.0 + 1.0e-11).all()


def test_bad():
    with pytest.raises(ValueError):
        kernel().solve([0], [[1.0]], [0.0, 1.0])
    with pytest.raises(ValueError):
        kernel().solve([1], [[1.0]], [0.0, -1.0])
    with pytest.raises(ValueError):
        kernel().solve([1], [[-1.0]], [0.0, 1.0])
    with pytest.raises(ValueError):
        law(*data(33), prior=[0.4, 0.4])
