from functools import lru_cache

import numpy as np
import pytest

from src.route_close import Boundary
from src.route_watch import lookup


def best(boundary, x):
    k = len(x)

    @lru_cache(None)
    def f(i, j, w):
        if i == j:
            return 0
        value = x[i, j - 1]
        assert j - i <= w and not boundary.start[i] and not boundary.end[j - 1]
        return value + max(
            [0]
            + [
                f(a, b, w - 1)
                for a in range(i, j)
                for b in range(a + 1, min(a + w, j + 1))
                if not boundary.start[a] and not boundary.end[b - 1]
            ]
        )

    return f(0, k, k)


@pytest.mark.parametrize("seed", range(200))
def test_plans(seed):
    rng = np.random.default_rng(seed)
    k = int(rng.integers(1, 10))
    start = np.r_[False, rng.random(k - 1) < 0.45]
    end = np.r_[rng.random(k - 1) < 0.45, False]
    rule = Boundary(start, end)
    cells = np.stack(np.triu_indices(k + 1), -1)
    opened = rule.close(cells)
    assert np.array_equal(opened, rule.close(opened))
    for (i, j), (a, b) in zip(cells, opened, strict=True):
        assert (i <= a < b <= j and not start[a] and not end[b - 1]) or a == b == 0
        for u in range(i, j):
            for v in range(u + 1, j + 1):
                if not start[u] and not end[v - 1]:
                    assert a <= u < v <= b
    s = rng.integers(-4, 7, (5, k, k))
    arbitrary = rule.general(s)
    for x, screen, score in zip(s, arbitrary.screens, arbitrary.value, strict=True):
        assert best(rule, x) == lookup(x, screen).sum() == score
    mono = np.maximum(s, 0)[:, ::-1].cumsum(1)[:, ::-1].cumsum(2)
    a = rule.enlarge(mono)
    b = rule.general(mono)
    assert np.array_equal(a.value, b.value)
    for x, screen, score in zip(mono, a.screens, a.value, strict=True):
        assert best(rule, x) == lookup(x, screen).sum() == score


def test_repair_discards_best():
    # The first block entails the last. The last can be read on its own.
    rule = Boundary(np.array([False, False]), np.array([True, False]))
    score = np.array([[5.0, 9.0], [0.0, 4.0]])
    path = rule.close([[0, 1], [0, 2]])
    assert lookup(score, path).sum() == 9
    assert rule.enlarge(score).value == 13
    assert rule.general(score).value == 13
    with pytest.raises(ValueError):
        rule.verify(np.array([[0, 1], [0, 2]]))
