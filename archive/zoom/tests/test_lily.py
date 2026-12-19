from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from src.lily import components, fraction, interpolation, occurrences, peak, sequence, spaced, value


@pytest.mark.parametrize("top", [1, 2, 7, 16, 30, 61, 83])
def test_exact_peaks(top):
    for terms, index, y, _ in sequence(top, min(top, 14)):
        candidates = [fraction(x, terms) for x in range(1, top + 1)]
        assert y == max(candidates) and index == candidates.index(y) + 1
        for g in ("log", "linear"):
            p = spaced(top, len(terms), g)
            assert len(p) == len(set(p)) and sorted(p) == list(p)
            t, v, _ = peak(top, p)
            assert v == max(fraction(x, p) for x in range(1, top + 1)) == fraction(t, p)


def test_interpolating():
    top = 32
    for m in range(1, 18):
        p = spaced(top, m, "log")
        x, y = interpolation(top, p)
        for a, b in product(range(1, top + 1), range(1, 14)):
            if m == 1:
                f = Fraction(1, b + p[0])
            else:
                i = next(i for i in range(m - 1) if p[i] <= a <= p[i + 1])
                lft, rgt = p[i : i + 2]
                f = (Fraction(rgt - a, b + lft) + Fraction(a - lft, b + rgt)) / (rgt - lft)
            diff = abs(f * (a + b) - 1)
            assert diff <= y
            if a == x and b == 1:
                assert diff == y


def test_kernel():
    p = (4, 1, 16, 9, 2, 11)
    x = np.arange(1, 29)
    y = np.r_[np.arange(1, 51), 1000, 10**10]
    f, v = components(x, p)
    g, w = components(y, p)
    exact = 1 / (x[:, None] + y[None, :])
    assert np.max(abs(f @ g.T / exact - 1 + v[:, None] * w[None, :])) < 5e-14
    assert np.array_equal(f[:, :2], components(x, p[:2])[0])
    with pytest.raises(ValueError):
        components([0], p)


def test_multiplicity():
    for a, b in product(["", "a", "aa", "baa", "aab", "abc", "c"], repeat=2):
        u = set(occurrences(a))
        v = set(occurrences(b))
        assert Fraction(2 * len(u & v), max(1, len(a) + len(b))) == value(a, b)
