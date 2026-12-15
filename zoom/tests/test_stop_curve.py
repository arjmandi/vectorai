from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from src.stop_curve import dynamic, frontier, solve, weighted_loss


@pytest.mark.parametrize("seed", range(240))
def test_exhaustive(seed):
    g = np.random.default_rng(seed)
    n = int(g.integers(1, 10))
    p = np.asarray([g.integers(-1, i) for i in range(n)])
    w = g.integers(1, 20, n)
    b = g.integers(0, w + 1)
    exact = solve(p, b, w, True)
    h = solve(p, b, w)
    assert h.pops < n and h.operations <= n * 12
    np.testing.assert_allclose(h.offer, exact.offer.astype(float), atol=2e-15)
    np.testing.assert_allclose(h.local, exact.local.astype(float), atol=2e-15)
    feasible = [
        np.asarray(z)
        for z in product([0, 1], repeat=n)
        if all(v < 0 or z[v] >= z[i] for i, v in enumerate(p))
    ]
    possible = np.vstack(feasible)
    gain = possible @ b
    cost = possible @ w
    test = set(exact.offer.tolist()) | {Fraction(i, 9) for i in range(10)}
    for x in test:
        a, pay = dynamic(p, b, w, x)
        mask = exact.offer > x
        np.testing.assert_array_equal(pay, mask)
        # Compare all feasible policies and both maximizers at ties.
        maximum = max(x.denominator * gain - x.numerator * cost)
        for m in (mask, exact.offer >= x):
            assert m @ (x.denominator * b - x.numerator * w) == maximum
    # In a continuous response each descendant is clipped by every ancestor.
    assert np.all(h.offer <= h.local + 1e-14)
    for count in (1, 4, 8, 19):
        u, v = frontier(p, b, w, count)
        assert np.all(u <= h.offer + 5e-14)
        assert np.all(v >= h.offer - 5e-14)
        assert np.max(v - u) <= (n - 1) / count + 5e-14
    r = g.random(n)
    for i, k in enumerate(p):
        if k >= 0:
            r[i] = min(r[i], r[k])
    for name in ("square", "log"):
        assert weighted_loss(r, b, w, name) + 1e-12 >= weighted_loss(h.offer, b, w, name)
    assert (
        weighted_loss(r, b, w, "square") - weighted_loss(h.offer, b, w, "square")
        >= w @ ((r - h.offer) ** 2) - 1e-11
    )


def test_grandchild_can_pay_for_parent():
    p = [-1, 0, 1, 1]
    b = [0, 0, 6, 0]
    w = [6, 6, 6, 1]
    x = solve(p, b, w, True)
    assert list(x.local) == [Fraction(1, 3), Fraction(1, 2), 1, 0]
    assert list(x.offer) == [Fraction(1, 3)] * 3 + [0]
    g = dynamic(p, b, w, Fraction(1, 5))[1]
    assert g.tolist() == [True, True, True, False]


def test_chain_and_fan_are_linear_sized():
    n = 8192
    for p in (np.arange(n) - 1, np.r_[-1, np.zeros(n - 1, dtype=int)]):
        h = solve(p, np.arange(n), np.full(n, n))
        assert h.operations < 64 * n and h.pops < n
        np.testing.assert_allclose(h.offer[0], h.offer.max())


def test_bad_forest():
    for parent, b, w in [
        ([0], [1], [2]),
        ([-1], [1], [0]),
        ([-1], [np.inf], [1]),
        ([-1, 1], [1, 1], [1, 1]),
    ]:
        with pytest.raises(ValueError):
            solve(parent, b, w)
    with pytest.raises(ValueError):
        frontier([-1], [3], [1], 2, 2)
