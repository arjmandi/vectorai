from itertools import product

import numpy as np
import pytest

from src.native import extension
from src.offer import Menu, bounds, threshold
from src.offer_accuracy import LEVELS, UNITS, intersect, refine, upper


@pytest.mark.parametrize("seed", range(47))
def test_grid(seed):
    r = np.random.default_rng(seed)
    n, k = 3, [1, 2, 4, 8][seed % 4]
    b = r.random((n, k))
    m = Menu.from_order(b, r.integers(10, 95, (n, k, 4)))
    pay = r.lognormal(-0.2, 1.8, (n, k, 4, 15))
    w = r.lognormal(0, 1.1, pay.shape)
    w /= w.sum(-1, keepdims=True)
    truth, grid = extension("offer_grid").study(b, pay, w, m.plan, np.asarray(LEVELS, "i"))
    exact = extension("offer").evaluate(b, pay, w, m.plan, False)
    np.testing.assert_allclose(truth[:, :, 0], exact, rtol=3e-14, atol=2e-14)
    assert np.all(exact[:, :, None, None] >= grid[..., 0] - 3e-12)
    assert np.all(exact[:, :, None, None] <= grid[..., 1] + 3e-12)
    for i, plan in enumerate(m.plan[:, -1]):
        p = np.flatnonzero(plan)
        floor = b[i, plan == 0].max(initial=0.0)
        x = (i, p, plan[p] - 1)
        knots, slopes = threshold(w[x], pay[x], floor)
        for t, steps in enumerate(LEVELS):
            lo, hi = bounds(knots, slopes, steps)
            np.testing.assert_allclose([lo + floor, hi + floor], grid[i, -1, t, 1], atol=1.0e-11)


@pytest.mark.parametrize("seed", range(103))
def test_upper(seed):
    g = np.random.default_rng(seed)
    n, k = 4, 4
    cap = 47
    c = g.integers(0, 32, (n, k))
    c[:, 0] = 0
    options = np.array(list(product(range(k), repeat=n)))
    rows = np.arange(n)
    feasible = options[c[rows, options].sum(1) <= cap]
    a = feasible[g.integers(0, len(feasible))]
    lo = g.random(c.shape)
    hi = lo + 0.4 * g.random(c.shape)
    certified, x = upper(c, cap, lo, hi, a)
    coarse, _ = upper(c, cap, lo, hi, a, False)
    raw = np.where(feasible == a, 0.0, hi[rows, feasible] - lo[rows, a])
    opt = raw.sum(1).max()
    assert opt <= certified + 1.0e-14 <= opt + n / UNITS + 1.0e-14
    assert certified <= coarse + 1.0e-14
    assert abs(np.where(x == a, 0.0, hi[rows, x] - lo[rows, a]).sum() - opt) <= n / UNITS
    truth = (lo + hi) * 0.5
    radii = np.array([0.5, 0.1, 0.01, 0.001, 0.0])
    shift = 0.2 * g.uniform(-0.45, 0.45, c.shape)
    center = truth[:, :, None] + shift[:, :, None] * radii
    endpoints = intersect(np.stack([center - radii, center + radii], -1), 1.6)
    best = truth[rows, feasible].sum(1).max()
    for tol in (1.0e-2, 1.0e-4, 1.0e-6):
        result = refine(c, cap, endpoints, tol)
        assert result.upper <= n * tol
        assert best - truth[rows, result.plan].sum() <= result.upper + 1.0e-13


def test_rare():
    z = np.zeros((1, 2))
    t = np.ones((1, 1, 2), "i")
    x = np.array([[[[0.0, 1.0e14]], [[0.0, 1.0]]]])
    p = np.array([[[[1.0 - 1.0e-14, 1.0e-14]], [[0.5, 0.5]]]])
    truth, grid = extension("offer_grid").study(z, x, p, t, np.asarray(LEVELS, "i"))
    np.testing.assert_allclose(truth[0, 0, 0], 1.5, atol=1.0e-13)
    assert np.ptp(grid[0, 0, -1, 0]) > 1.0e9
    assert np.ptp(grid[0, 0, -1, 1]) < 0.001


def test_bad():
    a = np.ones((1, 2))
    c = a.astype("i")
    with pytest.raises(ValueError):
        upper(c, 0, a, a, [1])
    with pytest.raises(ValueError):
        upper(c, 1, a, a, [2])
    with pytest.raises(ValueError):
        intersect(np.array([[[[1.0, 0.0]]]]), 1.0)
