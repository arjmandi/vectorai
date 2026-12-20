"""Enumerate every grid point at small resolutions, including left and right boundary ties."""

from fractions import Fraction

import pytest
from dyadic_price import price
from sign_interval import Interval


def test_all_short_dyadic_intervals():
    for order in range(6):
        size = 1 << order
        for a in range(size):
            for b in range(a + 1, size + 1):
                rec = Interval(19)
                rec.lo, rec.hi, rec.order = a, b, order
                for unit in (1, 2, 4, 8):
                    n, k = price(rec, unit)
                    best = next(
                        (x, j)
                        for x in range(n + 1)
                        for j in range(1 << (unit * x))
                        if Fraction(a, size) <= Fraction(j, 1 << (unit * x)) < Fraction(b, size)
                    )
                    assert best == (n, k)
    with pytest.raises(ValueError):
        price(rec, 0)
