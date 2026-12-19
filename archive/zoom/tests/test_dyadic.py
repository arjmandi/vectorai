from fractions import Fraction
from itertools import product
from math import prod

import numpy as np
import pytest

from src.dyadic import certify, scaled_log_bounds


def rational_hull(p, c):
    """Enumerate all subsets and select vertices using full rational rewards."""
    candidates = {}
    for bits in product([False, True], repeat=len(p)):
        cost = sum(int(r) for r, bit in zip(c, bits, strict=True) if bit)
        value = prod(
            (1 - Fraction(t) for t, bit in zip(p, bits, strict=True) if not bit), start=Fraction(1)
        )
        if cost not in candidates or candidates[cost][0] < value:
            candidates[cost] = (value, bits)
    points = []
    for cost in sorted(candidates):
        v, bits = candidates[cost]
        if points and v <= points[-1][1]:
            continue

        def slope(a, v=v, cost=cost):
            return (v - a[1]) / (cost - a[0])

        while len(points) > 1 and slope(points[-1]) >= points[-1][3]:
            points.pop()
        points.append((cost, v, bits, slope(points[-1]) if points else None))
    return points


def verify(p, fee, precision=None):
    a = certify(p, fee, precision=precision)
    oracle = rational_hull(p, fee)
    assert a.costs.tolist() == [x[0] for x in oracle]
    for j, point in enumerate(oracle):
        assert np.array_equal(a.at(j), point[2])
        if j == 0:
            continue
        price = point[3]
        assert a.exact(j - 1) == price
        assert (
            Fraction(a.lower[j - 1], 1 << a.shift)
            <= price
            <= Fraction(a.upper[j - 1], 1 << a.shift)
        )
        assert np.array_equal(a.open(price), oracle[j - 1][2])
        above = oracle[j - 1][3] if j > 1 else price + 1
        below = oracle[j + 1][3] if j + 1 < len(oracle) else 0
        assert a.locate((price + above) / 2) == j - 1
        assert a.locate((price + below) / 2) == j
    assert a.locate(0) == len(oracle) - 1
    assert a.locate(1) == 0
    return a


@pytest.mark.parametrize("seed", range(228))
def test_exact(seed):
    g = np.random.default_rng(seed)
    n = 1 + seed % 9
    p = g.uniform(size=n)
    c = g.integers(1, 63, size=n)
    if seed % 4 == 0:
        p = g.integers(0, 8, size=n) / 8
    elif seed % 4 == 1:
        p = 10.0 ** g.uniform(-300, -1, size=n)
    elif seed % 4 == 2:
        p = -np.expm1(-0.02 * c * (1 + g.normal(size=n) * 2e-15))
    verify(p, c, precision=5 if seed % 7 == 0 else None)


def test_repeated_tiny_and_impossible():
    zero = verify([0.0, 0.0], [1, 1])
    assert len(zero.costs) == 1
    tiny = np.nextafter(0.0, 1.0)
    verify([tiny, 2 * tiny, 0.0, 1e-200, np.nextafter(1.0, 0.0)], [2, 4, 8, 7, 9])
    # Exactly equal switching slopes: p1=1/2, p2=1/4 at costs 3 and 2.
    t = verify([0.5, 0.25], [3, 2], precision=1)
    assert len(t.costs) == 2 and t.work.products > 0
    assert t.locate(Fraction(1, 8)) == 0
    # Equal gains per unit log cost. Cost ratio two, q1 = q2^2.
    q = verify([0.75, 0.5, 0.5], [2, 1, 1])
    assert q.work.powers > 0
    assert q.order.tolist() == [0, 1, 2]
    verify([0.9, 0.6, 0.5], [3, 1, 1], precision=1)


def test_unusually_long_costs():
    a = verify([0.75, 0.503], [2**31 - 1, 2**30])
    assert a.costs[-1] > 2**31
    # Require the high-cost exact-key fallback in the comparator.
    v = verify([np.nextafter(0.75, 1.0), 0.5], [2**30, 2**29])
    assert v.work.powers
    with pytest.raises(ValueError):
        certify([0.5], [0])
    with pytest.raises(ValueError):
        certify([1.0], [2])
    with pytest.raises(ValueError):
        certify([0.5], [2], precision=-1)


@pytest.mark.parametrize("i", [1, 2, 3, 7, 20, 40, 50, 53])
def test_range_reduction(i):
    import decimal

    with decimal.localcontext() as ctx:
        ctx.prec = 120
        num = 1 if i % 2 else 3
        lo, hi = scaled_log_bounds(num, i + 1, 160, 29)
        reference = -(decimal.Decimal(num) / 2 ** (i + 1)).ln() * 2**160 / 29
        assert lo <= reference <= hi
