import numpy as np
import pytest

from src.scatter import gauss, gradient
from src.strips import solve
from src.strips_depth import TOL, integrate, logistic, magnitude, sweep


@pytest.mark.parametrize("tol", [0.1, 1e-4, 1e-8, 1e-11, 1e-14])
@pytest.mark.parametrize("rank", [1, 2, 4, 8, 32, 128])
def test_logistic(tol, rank):
    g = logistic(tol, rank)
    assert g.bound <= tol
    assert np.all(g.weights > 0)
    assert np.all(np.diff(g.t) >= 0)
    assert abs(g.weights.sum() - 1) < tol + 1e-15
    for m in {13, 123, 4011, 20000}:
        for j in (0, 1, min(rank - 1, m)):
            # An individual coefficient of the binomial law has unit
            # integral divided by m+1, including when it peaks at the edge.
            from scipy.special import gammaln, xlogy

            logs = (
                gammaln(m + 1)
                - gammaln(m - j + 1)
                - gammaln(j + 1)
                + xlogy(j, g.t)
                + xlogy(m - j, 1 - g.t)
            )
            got = g.weights @ np.exp(logs)
            assert abs(got - 1 / (m + 1)) < tol + 2e-13


@pytest.mark.parametrize("seed", range(19))
def test_endpoint_products(seed):
    rng = np.random.default_rng(seed + 105)
    k = 1 + seed % 9
    m = 5 + seed * 3
    g = logistic(1e-8, k)
    a, b = rng.uniform(size=(2, m))

    def calc(t):
        p = a[None, :] * (1 - t[:, None]) + b[None, :] * t[:, None]
        count = np.zeros((len(t), k))
        count[:, 0] = 1.0
        for j in range(m):
            y = p[:, j : j + 1]
            count[:, 1:] = count[:, 1:] * (1 - y) + count[:, :-1] * y
            count[:, 0] *= 1 - p[:, j]
        return count @ np.linspace(1.0, 0.1, k)

    z, w = gauss((m + 2) // 2)
    assert abs(w @ calc(z) - g.weights @ calc(g.t)) < g.bound + 1e-13


@pytest.mark.parametrize("m", [1, 2, 3, 7, 30, 128, 512, 1024, 4096])
@pytest.mark.parametrize("seed", [312, 754])
def test_sweep(m, seed):
    rng = np.random.default_rng(m + seed)
    q = rng.uniform(0.0, 0.75, m)
    v = rng.uniform(0, 2, (m, 4))
    if seed % 3 == 0:
        q[: m // 4] = 0
        v = np.floor(v * 4) / 2
    p = rng.dirichlet([0.2, 0.3, 0.4, 0.7], m)
    a = (p * v).sum(1)
    fixed = rng.random(m) < 0.05
    args = (q, a, v, p, fixed)
    solution = solve(*args)
    mag = magnitude(args)
    for k in ("sinc", "fast_sinc", "full"):
        if k == "full" and m > 128:
            continue
        approx, trace = integrate(args, k)
        assert np.all(np.abs(solution.prices - approx) <= 2 * TOL * mag + 3e-13)
        assert trace["sorted"] <= trace["events"]
        assert trace["visits"] <= trace["sorted"] * trace["nodes"]
        np.testing.assert_array_equal(approx[fixed], 0)
    for n in (1, 5):
        times, w = gauss(n)
        _, g = gradient(*(x[None] for x in args), times)
        actual, _ = sweep(args, times, w, 0.0)
        np.testing.assert_allclose(actual, w @ g[0], rtol=0.0, atol=2e-12)


@pytest.mark.parametrize("eps", [0.01, 0.05, 0.1, 0.3, 0.6])
@pytest.mark.parametrize("t", [0.0, 0.02, 0.24, 0.89, 1.0])
def test_clipping_bound(eps, t):
    rng = np.random.default_rng(87322)
    n = 819
    q = rng.uniform(0.10, 0.9, n)
    v = rng.integers(0, 80, (n, 7)) / 80
    p = rng.dirichlet(np.ones(v.shape[1]), n)
    a = (v * p).sum(1)
    args = (q, a, v, p, np.zeros(n, bool))
    actual, stat = sweep(args, [t], [1.0], eps)
    ref, _ = sweep(args, [t], [1.0], 0.0)
    assert stat["cutoff"] > 0.0
    assert stat["sorted"] < stat["events"]
    assert np.all(np.abs(actual - ref) <= magnitude(args) * eps / 2 + 1e-13)


@pytest.mark.parametrize("n", [1, 2, 256, 512, 4096, 32768])
def test_identical(n):
    v = np.tile([0.0, 2.0], (n, 1))
    args = (np.full(n, 0.5), np.ones(n), v, np.full_like(v, 0.5), np.zeros(n, bool))
    delta = 2 * (1 - 0.75**n) - (1 - 0.5**n)
    for k in ("sinc", "fast_sinc"):
        actual, _ = integrate(args, k)
        assert np.max(np.abs(actual - delta / n)) < 1e-11
    few, _ = integrate(args, "five")
    if n >= 4096:
        assert abs(few.sum() - delta) > 0.95


def test_bad():
    for t, k in ((-1, 1), (1e-17, 1), (0.1, 0), (0.1, 1.5)):
        with pytest.raises(ValueError):
            logistic(t, k)
    x = np.ones(4)
    args = (x / 2, x, x[:, None], x[:, None], x > 0)
    for nodes, w, cut in (
        ([0.0], [1.0], -1),
        ([0.1], [0.0], 0),
        ([0.1, 0.2], [1.0], 0),
        ([1.3], [1.0], 0),
    ):
        with pytest.raises(ValueError):
            sweep(args, nodes, w, cut)
