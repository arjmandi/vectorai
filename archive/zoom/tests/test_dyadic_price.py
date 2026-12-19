from dataclasses import replace
from fractions import Fraction
from math import nextafter

import numpy as np
import pytest

from experiments.dyadic_run import compact, costdiff, local
from src.claim_mask import Requirements
from src.dyadic import certify
from src.dyadic_price import ceil_unit, encode, verify


@pytest.mark.parametrize("seed", range(131))
def test_rounding(seed):
    g = np.random.default_rng(seed)
    number = int.from_bytes(g.bytes(200))
    for k in (0, 1, 2, 40, 52, 53, 54, 55, 80, 900, 1021, 1073, 1074, 1075, 2049):
        n = number % (1 << k) if seed % 9 else 1 << k
        for num in (n, 1, min(n, 65535)):
            y = ceil_unit(num, k)
            val = Fraction(num, 1 << k)
            assert Fraction(y) >= val
            if y:
                assert Fraction(nextafter(y, 0.0)) < val


@pytest.mark.parametrize("seed", range(132))
def test_edges(seed):
    g = np.random.default_rng(seed + 256)
    n = 2 + seed % 10
    p = g.uniform(size=n)
    c = g.integers(1, 63, n)
    if seed % 3 == 0:
        p = np.ldexp(p, -g.integers(0, 1078, n))
    if seed % 5 == 1:
        p = p.round(1).clip(0, 0.99)
    p[0] = 0
    a = certify(p, c, precision=2 if seed % 4 == 0 else None)
    b = encode(a)
    verify(a, b)
    probes = np.unique(
        np.r_[0.0, 1.0, b.keys, np.nextafter(b.keys, 0.0), np.nextafter(b.keys, 1.0)]
    )
    np.testing.assert_array_equal(b.indices(probes), [a.locate(float(y)) for y in probes])
    prev = np.zeros(n, bool)
    current = 0
    for x in probes:
        match = b.locate(x)
        prev[b.change(current, match)] ^= True
        assert np.array_equal(prev, a.open(x))
        current = match
    if len(b.keys):
        bad = b.keys.copy()
        bad[-1] = np.nextafter(bad[-1], 1.0)
        with pytest.raises(ArithmeticError):
            verify(a, replace(b, keys=bad))
    # With a different law the exact view list differs at many positions.
    q = Requirements(1 - p.clip(0.01, 0.99), 1 - p.clip(0.01, 0.99), c)
    other = local(q)
    costs = np.union1d(a.costs, other.costs)
    diff = (compact(a, costs) != compact(other, costs)).sum(1)
    assert costdiff(a, other, n) == (len(costs), (diff > 0).sum(), diff.sum(), diff.max())


def test_indistinguishable_switches():
    tiny = np.nextafter(0.0, 1.0)
    a = certify([tiny, 2 * tiny], [16, 8])
    b = encode(a)
    verify(a, b)
    assert len(b.keys) == 2 and b.keys[0] == b.keys[1] == tiny
    assert b.locate(0) == 2 and b.locate(tiny) == 0
    assert b.locate(1) == 0
    assert b.locate(2**10000) == 0
    assert not b.open(1).any()
    for x in (np.nan, -0.01, np.inf, Fraction(1, 3), [0.0, 1.0]):
        with pytest.raises(ValueError):
            b.locate(x)
    a = certify([0.0, 0.0], [8, 9])
    z = encode(a)
    verify(a, z)
    assert z.locate(0) == 0
    assert z.locate(0.0) == 0
