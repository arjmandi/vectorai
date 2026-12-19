import itertools

import numpy as np
import pytest

from src.allowance import choose
from src.review_spend import DEPTH, SCALE, allocate, order, prices


@pytest.mark.parametrize("seed", range(200))
def test_visible_curve(seed):
    rng = np.random.default_rng(seed)
    n, m = rng.integers(1, 6, size=2)
    a = rng.integers(-10, 11, size=(n, m))
    w = rng.integers(0, 20, size=(n, m))
    cap = int(w.min(1).sum() + rng.integers(0, 60))
    z = allocate(a, w, cap)
    # This checks all prices, not just the call cap.
    best = {}
    for idx in itertools.product(range(m), repeat=n):
        cost = w[np.arange(n), idx].sum()
        if cost > cap:
            continue
        benefit = a[np.arange(n), idx].sum()
        best[cost] = max(best.get(cost, -1000), benefit)
    frontier = []
    for cost in sorted(best):
        if not frontier or frontier[-1][1] < best[cost]:
            frontier.append((cost, best[cost]))
    np.testing.assert_array_equal(z.cost, [t[0] for t in frontier])
    np.testing.assert_array_equal(z.gain, [t[1] * SCALE for t in frontier])


@pytest.mark.parametrize("seed", range(100))
def test_long_menu(seed):
    rng = np.random.default_rng(seed + 557)
    n = 32
    a = rng.normal(size=(n, len(DEPTH)))
    w = prices(rng.integers(1, 385, size=(n, 96)))
    cap = int(w[:, -1].sum() // rng.choice([2, 4, 8, 16]))
    p = order(a, w, cap)
    # Compare independently with an integer DP at reduced prices.
    fees = w // 8
    costs = fees.astype("i")
    outside = choose(np.rint(a * SCALE).astype("i"), costs, cap // 8)
    result = order(a, costs, cap // 8)
    assert outside.gain == result.gain[-1]
    first = np.minimum(p.choice, 2)
    b = rng.normal(size=a.shape)
    updated = order(b, w, cap, first)
    assert np.all(updated.choice >= first)
    assert np.array_equal(updated.choice[first < 2], first[first < 2])
    assert np.sum(w[np.arange(n), updated.choice]) <= cap


def test_bad_calls():
    a = np.ones((2, 2))
    w = np.ones((2, 2), "i")
    for x, y, z in [
        (a, w, 0),
        (a, np.ones((3, 2), "i"), 3),
        (a * 3000, w, 5),
        (a, -w, 5),
        (a, w, -1),
        (a, w, 10**11),
        (np.ones((33, 2)), np.zeros((33, 2), "i"), 9),
        (a, w, 2.1),
    ]:
        with pytest.raises(ValueError):
            allocate(x, y, z)
    with pytest.raises(ValueError):
        prices(w)
    with pytest.raises(ValueError):
        order(a, w, 9)
