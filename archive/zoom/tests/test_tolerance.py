"""Every case split, including zero and saturated capacities, against explicit enumeration."""

import itertools

import numpy as np
import pytest

from src.tolerance import METHODS, prices, solve
from src.withhold import Signal


def oracle(c, v, b):
    pool = np.array(list(itertools.product((0, 1), repeat=len(c))), int)
    pool = pool[pool @ c <= b]
    values = pool @ v
    return np.array(
        [
            [values[pool[:, i] == 0].max(), (values[pool[:, i] == 1] - v[i]).max(initial=-1.0)]
            for i in range(len(c))
        ]
    )


@pytest.mark.parametrize("seed", range(200))
def test_capacity(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 12))
    cap = int(rng.integers(1, 6 * n + 1))
    width = int(rng.integers(1, n + 1))
    cost = rng.integers(1, 15, n)
    values = rng.exponential(size=n)
    family = seed % 10
    if family == 1:
        values[:] = 0.0
    if family == 2:
        values = rng.integers(0, 4, n).astype(float)
    if family == 3:
        values = cost.astype(float)
    if family == 4:
        values = cost * (1 + 1e-14 * rng.normal(size=n))
    if family == 5:
        values[:] = 1.0
    if family == 6:
        values *= 1.0e-19
    if family == 7:
        cost[:] = 1
    if family == 8:
        cost[0] = cap
    if family == 9:
        cost[0] = cap + 1
    ref = oracle(cost, values, cap)[:width]
    for name in METHODS:
        actual, log = solve(cost[None], values[None], cap, width, name)
        np.testing.assert_allclose(actual[0], ref, rtol=1.0e-11, atol=2.0e-13 * values.sum())
        assert all((a >= 0).all() for a in log.values())


@pytest.mark.parametrize("goal", ["mass", "complete"])
@pytest.mark.parametrize("seed", range(24))
def test_channel(seed, goal):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.000001, 0.9999, (6, 74))
    c = rng.integers(1, 200, p.shape)
    cap = int(rng.integers(5, 350))
    width = int(rng.integers(1, 74))
    v = -np.log1p(-p) if goal == "complete" else p
    a, b = rng.uniform(0.01, 1.0, (2, len(c), width, 5))
    signal = Signal(a / a.sum(2, keepdims=True), b / b.sum(2, keepdims=True))
    ref = signal.value(p, c, cap, goal)
    for name in METHODS:
        pair, _ = solve(c, v, cap, width, name)
        np.testing.assert_allclose(prices(signal, p, pair, goal), ref, atol=5.0e-13)


@pytest.mark.parametrize("name", METHODS)
def test_boundaries(name):
    for cap in (1, 2, 6, 7, 9, 10, 75, 400):
        c = np.array([[7, 8, 2, 3, 7, 6, 1, 1, 9, 7]])
        v = np.array([[0.25, 0.25, 0.5, 0.5, 0.4, 0.7, 0.1, 0.13, 0.01, 0.03]])
        for m in range(1, c.shape[1] + 1):
            a, _ = solve(c, v, cap, m, name)
            np.testing.assert_allclose(a[0], oracle(c[0], v[0], cap)[:m], atol=5.0e-13)
    for cost, u, cap, m in [
        ([[0]], [[1.0]], 1, 1),
        ([[1.1]], [[1]], 1, 1),
        ([[1]], [[np.inf]], 1, 1),
        ([[1]], [[1]], -1, 1),
        ([[1]], [[1]], 1, 2),
        ([[7]], [[-0.01]], 1, 1),
    ]:
        with pytest.raises(ValueError):
            solve(cost, u, cap, m, name)
