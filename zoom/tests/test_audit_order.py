from fractions import Fraction
from itertools import combinations

import numpy as np
import pytest

from src.audit_order import deadlines, needed, overlaps, schedule, still


def brute(a, b):
    v = [(Fraction(float(x)), Fraction(float(y))) for x, y in zip(a, b, strict=True)]
    points = {Fraction(0), Fraction(1)}
    for (x, y), (h, t) in combinations(v, 2):
        if y != t and 0 < (r := (h - x) / (y - t)) < 1:
            points.add(r)
    pts = sorted(points)
    seen = set(pts)
    for r, s in zip(pts, pts[1:], strict=False):
        seen.add((r + s) / 2)
    return [
        sorted(range(len(a)), key=lambda i, t=t: -(v[i][0] + t * v[i][1])) for t in sorted(seen)
    ]


@pytest.mark.parametrize("seed", range(125))
def test_grid_and_pair(seed):
    r = np.random.default_rng(seed)
    n = 2
    m = int(r.integers(2, 9))
    k = int(r.integers(1, m))
    y = r.integers(-3, 4, (n, m)).astype(float)
    slope = r.integers(-5, 6, (n, m)).astype(float)
    if seed % 3 == 0:
        slope = slope * 2.0 ** r.integers(-30, 20, (n, m))
        y = y * 2.0 ** r.integers(-30, 20, (n, m))
    if seed % 11 == 0:
        slope.fill(0)
    path = overlaps(y, slope)
    opening = r.integers(0, m, n)
    step = schedule(r.normal(size=(n, m)), opening, k, seed % 2 == 0)
    assert (step[np.arange(n), opening] == 0).all()
    assert np.all((step == 0).sum(1) == k)
    x = deadlines(path, step, k)
    for i in range(n):
        seq = brute(y[i], slope[i])
        union = set().union(*(row[:k] for row in seq))
        assert set(np.flatnonzero(x.target[i])) == union
        assert set(np.flatnonzero(needed(path[:, :, :1], k)[i])) == set(seq[0][:k])
        for h in range(int(step.max()) + 1):
            active = step <= h
            threats = still(path, k, active)[i]
            q = set(np.flatnonzero(active[i]))
            recovers = all([a for a in row if a in q][:k] == row[:k] for row in seq)
            assert bool(x.question[i] <= h) == recovers
            for j in range(m):
                risky = j not in q and any(
                    j in [a for a in row if a in q or a == j][:k] for row in seq
                )
                assert threats[j] == risky == (x.exact[i, j] > h)
                if h == 0:
                    assert (x.conservative[i, j] > 0) == risky
            if not recovers:
                assert threats.any()


def test_single_time():
    # Site zero is never above both rivals on an open segment.
    a = np.array([[0.0, 1.0, -1.0]])
    b = np.array([[0.0, -2.0, 2.0]])
    p = overlaps(a, b)
    np.testing.assert_array_equal(needed(p, 1), [[True, True, True]])
    with pytest.raises(ValueError):
        overlaps(a, np.empty((2, 0)))
    with pytest.raises(ValueError):
        deadlines(p, np.ones_like(a, dtype=int), 1)
    with pytest.raises(ValueError):
        schedule(a, np.array([4]), 1)
