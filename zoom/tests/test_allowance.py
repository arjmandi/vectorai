from itertools import product

import numpy as np
import pytest

from src.allowance import choose


@pytest.mark.parametrize("seed", range(160))
def test_exhaustive(seed):
    g = np.random.default_rng(seed)
    n = g.integers(1, 7)
    m = g.integers(1, 6)
    c = g.integers(0, 12, size=(n, m))
    v = g.integers(-15, 15, size=(n, m))
    floor = c.min(1).sum()
    plan = np.array(list(product(range(m), repeat=n)))
    raw = v[np.arange(n), plan].sum(1)
    cost = c[np.arange(n), plan].sum(1)
    for budget in range(floor, c.max(1).sum() + 2, 2):
        hit = cost <= budget
        high = raw[hit].max()
        least = cost[hit & (raw == high)].min()
        for mode in ("full", "core", "round"):
            result = choose(v, c, budget, mode)
            assert result.upper >= high * result.den
            assert result.rounded <= high
            assert result.gain == v[np.arange(n), result.actions].sum()
            assert result.spent == c[np.arange(n), result.actions].sum()
            assert result.spent <= budget
            if mode != "round":
                assert result.gain == high
                assert result.spent == least
            else:
                assert result.gain == result.rounded
            assert result.upper == (
                result.num * budget + (v * result.den - c * result.num).max(1).sum()
            )


@pytest.mark.parametrize("seed", range(25))
def test_compared_dp(seed):
    g = np.random.default_rng(seed)
    n, m = 128, 17
    c = g.integers(20, 250, (n, m))
    c[:, 0] = 0
    v = g.integers(-500000, 1200000, (n, m))
    v[:, 0] = 0
    cap = n * (seed + 1) * 5
    p, q = (choose(v, c, cap, mode) for mode in ("core", "full"))
    assert p.gain == q.gain and p.spent == q.spent
    assert np.array_equal(p.actions, q.actions)
    assert p.transitions <= q.transitions


def test_overflow_and_empty():
    c = np.array([[0, 1], [0, 2]])
    v = np.ones_like(c)
    assert choose(v, c, 3).spent == 0
    for a, b, n in [
        (v, c, -1),
        (v, c + 1, 1),
        (v.astype(float), c, 1),
        (v * 2**40, c, 1),
        (v, c * 2**32, 1),
        (v, c[:1], 1),
    ]:
        with pytest.raises(ValueError):
            choose(a, b, n)
