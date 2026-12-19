from itertools import product

import numpy as np
import pytest

from src.repair_cost import winner
from src.repair_curve import approval, lower


@pytest.mark.parametrize("seed", range(121))
def test_exact_curve(seed):
    g = np.random.default_rng(seed)
    n = 1 + int(g.integers(10))
    free = g.integers(0, 20, n)
    exact = free + g.integers(0, 8, n)
    best, order = lower(exact, free)
    price = exact.copy()
    for k in range(n + 1):
        if k:
            j = order[k - 1]
            price[j] = free[j]
        assert price.sum() == best[k]
    check = np.full(n + 1, 2**30)
    for bits in product((False, True), repeat=n):
        check[sum(bits)] = min(check[sum(bits)], np.where(bits, free, exact).sum())
    np.testing.assert_array_equal(check, best)


@pytest.mark.parametrize("seed", range(50))
def test_withdrawal(seed):
    g = np.random.default_rng(seed)
    s = g.normal(size=(5, 4))
    a = g.integers(1, 20, s.shape)
    s[:, 0] = -1e8
    a[:, 0] = 0
    ok = np.ones_like(s, bool)
    ok[:, 0] = False
    valid = g.random(s.shape) < 0.3
    valid[:, 0] = False
    valid[0, 2] = True
    ties = g.permutation(5)
    (x, choice), (y, z) = approval(s, valid, a, ties, ok)
    assert x == a[valid].min() and y == a[ok].min()
    for w in (choice, z):
        j = winner(s, ties, w)
        assert w[j] > 0


def test_bad_prices():
    with pytest.raises(ValueError):
        lower([0, 5], [1, 1])
    with pytest.raises(ValueError):
        lower([], [])
