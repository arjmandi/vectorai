import numpy as np
import pytest

from src.guten_acquire import NAMES
from src.guten_price import choose, frontier, interval, price_draws


def test_half_point_rule_price_ties():
    x = np.arange(len(NAMES)) * 2 + 1
    x[2] = x[3] = 3
    x[4] = x[5] = 12
    a = np.broadcast_to(x, (20, 10, len(x)))
    marks = np.zeros((20, 10, 3, len(x)), bool)
    z = marks.reshape(-1, len(x))
    for j, k in enumerate([96, 97, 99, 99, 101, 96, 100]):
        z[:k, j] = 1
    r = choose(marks.transpose(0, 1, 3, 2), a)
    assert r == dict(cap=NAMES[2], hits=99, full=100, displays=600, positions=600)
    z[97:101, 2:4] = False
    assert choose(marks.transpose(0, 1, 3, 2), a)["cap"] == NAMES[1]


def test_best_mixture_can_ignore_budget():
    y, a, b, p = frontier(
        [[0, 1, 9], [0, 2, 2], [9, 0, 9]], [[3, 2, 0], [1, 2, 2], [1, 0, 3]], [4, 2, 3]
    )
    np.testing.assert_array_equal(y, [3, 2, 1])
    np.testing.assert_array_equal(a, [0, 1, 1])
    np.testing.assert_array_equal(b, [0, 1, 2])
    np.testing.assert_allclose(p, [0, 0, 1 / 3])


def test_mixture_exhaustive():
    rng = np.random.default_rng(42)
    x = rng.integers(0, 12, (330, 14))
    y = rng.integers(-20, 17, x.shape)
    limits = x.min(1) + rng.integers(0, 13, len(x))
    best, a, b, p = frontier(x, y, limits)
    for i, (r, h, m) in enumerate(zip(x, y, limits, strict=True)):
        brute = max(h[r <= m])
        for j, k in np.ndindex(len(r), len(r)):
            if r[j] < m < r[k]:
                share = (m - r[j]) / (r[k] - r[j])
                brute = max(brute, h[j] * (1 - share) + h[k] * share)
        assert np.isclose(best[i], brute)
        assert (1 - p[i]) * r[a[i]] + p[i] * r[b[i]] <= m + 1e-10
    with pytest.raises(ValueError):
        frontier([[3]], [[1]], [2])


def test_book_draw():
    w = price_draws(731, 10, 5)
    assert w.shape == (11, 5)
    assert (w[0] == 1).all() and (w.sum(1) == 5).all()
    assert interval(w.sum(1)) == (5, 5, 5)
