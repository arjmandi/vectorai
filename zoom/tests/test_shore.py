from math import comb

import mpmath as mp
import numpy as np
import pytest
from scipy.special import roots_legendre

from src.shore import TOL, compress, integrate, rule
from src.shore_gauss import high_gauss, lower, marginal, sufficient, supplied, true, two_strips
from src.strips_depth import sweep
from src.strips_scale import make


@pytest.mark.parametrize("rank", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("n", [1, 2, 7, 17, 100, 4096, 1048576, 1 << 50])
@pytest.mark.parametrize("tol", [1e-5, 1e-11])
def test_bounds(n, rank, tol):
    g = rule(n, tol, rank)
    h = rule(n, tol, rank, False)
    assert g.bound <= 0.801 * tol
    assert 0 < g.weights.min() and np.all(g.x >= 0) and np.all(g.x <= 1)
    assert g.weights.sum() == pytest.approx(1, rel=tol, abs=2e-15)
    assert np.max(abs(g.x + g.rest - 1)) < 2e-15
    assert len(g.x) <= len(h.x) and g.error_check < 5e-14
    if g.moment:
        assert len(g.x) == 2 * (g.central + g.moment) + 1
        for ell in range(2 * g.moment):
            assert abs(g.weights @ (g.x**ell) - h.weights @ (h.x**ell)) < 2e-14
    if rank == 1:
        assert g.bound + g.cut * n * g.weights.sum() <= tol


@pytest.mark.parametrize("k", [1, 2, 5, 10, 14])
def test_gauss_discrete(k):
    rng = np.random.default_rng(k)
    x, w = rng.random((2, 63))
    p, u, err = compress(x, w, k)
    assert len(p) == k and min(p) >= min(x) - 1e-12 and max(p) <= max(x) + 1e-12
    for j in range(2 * k):
        assert abs((x**j) @ w - (p**j) @ u) < 1e-12


@pytest.mark.parametrize("seed", range(14))
def test_laws(seed):
    rng = np.random.default_rng(864 + seed)
    n = 2 + seed * 3
    d = seed % 5 + 1
    v = rng.uniform(size=(n, d))
    p = rng.dirichlet(np.ones(d), size=n)
    q = rng.random(n) * 0.99999
    args = (q, rng.random(n), v, p, rng.random(n) < 0.2)
    x, w = roots_legendre((n + 1) // 2)
    exact = sweep(args, (x + 1) / 2, w / 2)[0]
    for g in (rule(n), rule(n, packed=False)):
        for mode in (False, True):
            price, _ = integrate(args, g, mode)
            assert np.sum(abs(price - exact)) < TOL


def binomial_value(n, t, k):
    return sum(comb(n, j) * t**j * (1 - t) ** (n - j) for j in range(min(n + 1, k)))


@pytest.mark.parametrize("n", [3, 17, 79, 512])
def test_finite_rank(n):
    for k in (1, 2, 3, 6):
        g = rule(n, rank=k)
        # Uniform inclusion. Reward is the count capped at k.
        # All partials are the probability of at most k-1 other successes.
        y = binomial_value(n - 1, g.x, k)
        assert abs(n * (g.weights @ y) - min(n, k)) < TOL


@pytest.mark.parametrize("n", [16, 64, 1024, 32768, 1048576])
def test_resolution(n):
    with mp.workdps(55):
        target = true(n, 0.25)
        grid = rule(n)
        assert abs(supplied(n, 0.25, grid.x, grid.weights) - target) < 2 * TOL
        m = sufficient(n, 0.25, TOL)
        assert two_strips(n, 0.25, m) <= 2 * TOL < two_strips(n, 0.25, m - 1)
        if n <= 32768:
            v, _, rest = high_gauss(n, 0.25, m)
            assert abs(v - target) <= 2 * TOL + rest
            if lower(n) > 1:
                v = high_gauss(n, 0.25, lower(n) - 1)[0]
                assert abs(v - target) > 0.25


@pytest.mark.parametrize("n", [2, 3, 4, 9, 16, 63, 128])
def test_high_legendre(n):
    with mp.workdps(60):
        for a in (0.25, 0.0625):
            m = (n + 1) // 2
            y, used, tail = high_gauss(n, a, m)
            assert abs(y - true(n, a)) < mp.mpf("1e-39") + tail
            assert used > 0 and tail >= 0


@pytest.mark.parametrize("power", [8, 10, 14, 18])
def test_dyadic_lower_bound(power):
    n = 2**power
    grid = [4 * 2**j / n for j in range(power - 3)]
    for t in (0, 0.00001, 0.002, 0.02, 0.1, 0.5, 0.9, 1):
        with mp.workdps(50):
            vals = [marginal(n, a, t) for a in grid]
            assert min(vals) >= 0 and sum(vals) <= 9 * max(vals)


def test_close_scores():
    n = 8192
    for name in ("symmetric", "close", "random"):
        data = make(name, n)
        a = integrate(data, rule(n), True)[0]
        b = integrate(data, rule(n, packed=False), True)[0]
        assert np.sum(abs(a - b)) < 1e-11
        if name == "symmetric":
            assert np.sum(abs(a - 1 / n)) < 1e-11


def test_bad():
    for call in (
        lambda: rule(0),
        lambda: rule(1, 1e-16),
        lambda: rule(2, rank=-5),
        lambda: rule(10, rank=2).cut,
        lambda: lower(8),
        lambda: integrate(make("random", 9), rule(8), True),
    ):
        with pytest.raises(ValueError):
            call()
