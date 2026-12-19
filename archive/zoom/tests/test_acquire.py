from functools import lru_cache

import numpy as np
import pytest

from src.acquire import calculate, evaluate, spend, values


def reward(p, k, weight):
    score = np.sort(p, axis=1)[:, ::-1]
    return np.sum(
        [
            a @ np.ones(len(a)) * u
            for a, u in zip(
                (row[:depth] for row, depth in zip(score, k, strict=True)), weight, strict=True
            )
        ]
    )


def exact(p, k, cost, budget, weight):
    # Independent U_i per passage. Exactly the same uniform draw sets all
    # list indicators on that document, creating strong within-item dependence.
    outcomes = []
    m, n = p.shape
    for v in p.T:
        edges = np.unique(np.r_[0, v, 1])
        outcomes.append([(v > lo, hi - lo) for lo, hi in zip(edges[:-1], edges[1:], strict=True)])

    @lru_cache(None)
    def visit(state, left):
        x = p.copy()
        for i, a in enumerate(state):
            if a >= 0:
                x[:, i] = outcomes[i][a][0]
        best = reward(x, k, weight)
        for i, a in enumerate(state):
            if a >= 0 or cost[i] > left:
                continue
            z = 0.0
            for b, (_, mass) in enumerate(outcomes[i]):
                path = state[:i] + (b,) + state[i + 1 :]
                z += mass * visit(path, left - cost[i])
            best = max(best, z)
        return best

    return visit((-1,) * n, budget) - reward(p, k, weight)


@pytest.mark.parametrize("seed", range(84))
def test_adaptive(seed):
    rng = np.random.default_rng(seed)
    m, n = rng.integers(1, 4), rng.integers(2, 6)
    p = rng.integers(0, 9, (m, n)) / 8
    k = rng.integers(1, n + 1, m)
    cost = rng.integers(1, 5, n)
    budget = rng.integers(0, cost.sum() + 1)
    w = rng.integers(0, 6, m) / 3
    a = exact(p, k, cost, budget, w)
    b = calculate(p, k, cost, budget, w, True)
    c = calculate(p, k, cost, budget, w)
    assert a >= -1e-8 and a <= b.bound + 1e-8
    assert b.bound <= c.bound + 1e-8 and abs(c.surplus) < 1e-8
    t, gains = values(p, k, w)
    bought = spend(gains, cost, budget, np.zeros(n, bool))
    assert cost[bought].sum() <= budget
    assert gains[bought].sum() <= c.bound + 1e-8
    assert gains[bought].sum() + gains.max() + 1e-8 >= c.bound
    assert evaluate(p, k, cost, budget, w, b.prices, b.multiplier).bound == pytest.approx(b.bound)


def test_single_reward():
    # A perfect one-item prediction can attain the bound at a tied boundary.
    assert calculate([[0.5, 0.5]], 1, [1, 1], 1, optimal=True).bound == pytest.approx(0.25)
    assert calculate([[0.5, 0.5]] * 2, 1, [1, 1], 1, optimal=True).bound == pytest.approx(0.5)
    assert calculate([[0.5, 0.5]], 2, [1, 1], 1).bound == pytest.approx(0)
    assert calculate([[0.1, 0.8]], 1, [1, 1], 2, optimal=True).bound < 0.11
    assert calculate([[0.1, 0.8]], 1, [1, 1], 0, optimal=True).bound == pytest.approx(0)


def test_price():
    p = np.array([[0.9, 0.9, 0.42], [0.4, 0.7, 0.5]])
    t, v = values(p, [1, 1])
    np.testing.assert_allclose(t, [0.9, 0.6])
    np.testing.assert_allclose(v, [0.09 + 0.16, 0.09 + 0.18, 0.042 + 0.2])
    np.testing.assert_array_equal(spend(v, [1, 2, 1], 2, [False, True, False]), [0, 2])
    np.testing.assert_array_equal(spend(v, [1, 2, 1], 2, [True, True, False]), [2])


@pytest.mark.parametrize(
    "p,k,w,b",
    [
        ([0.1, 0.2], 1, [1, 1], 1),
        ([[0.9, 1.1]], 1, [1, 1], 1),
        ([[0, -0.1]], 1, [1, 1], 1),
        ([[0, np.nan]], 1, [1, 1], 1),
        ([[0, 0]], 0, [1, 1], 1),
        ([[0, 0]], 3, [1, 1], 1),
        ([[0, 0]], 1, [0, 1], 1),
        ([[0, 0]], 1, [1, 1], -1),
        ([[0, 0]], 1, [1, 1], np.inf),
        ([[0, 0]], 1, [1], 1),
    ],
)
def test_bad(p, k, w, b):
    with pytest.raises(ValueError):
        calculate(p, k, w, b)
