from fractions import Fraction
from itertools import product
from math import comb

import numpy as np
import pytest

from src.discount_curve import discounts
from src.harmonic_integer import UNIT, convert, enclose, ordered, sufficient, vector
from src.native import extension


def normalized(data):
    v = [Fraction(float(x)) for x in data]
    return [x / sum(v) for x in v]


def rational(p, a, b, disc):
    """Enumerate all outcomes under each hypothesis without a change of measure."""
    n = len(p) - 1
    d = [Fraction(float(x)) for x in disc]
    p, a, b = normalized(p), normalized(a), normalized(b)
    value = {}
    for visible in product((False, True), repeat=n):
        locations = [i for i in range(n) if visible[i]]
        val = Fraction(0)
        for replies in product(range(len(a)), repeat=len(locations)):
            hyp = p[:-1].copy()
            for place, reply in zip(locations, replies, strict=True):
                hyp = [q * (b[reply] if i == place else a[reply]) for i, q in enumerate(hyp)]
            val += sum(v * w for v, w in zip(sorted(hyp, reverse=True), d, strict=False))
        value[visible] = val
    ans = []
    for i in range(n):
        score = Fraction(0)
        for vis, z in value.items():
            if vis[i]:
                low = vis[:i] + (False,) + vis[i + 1 :]
                score += (z - value[low]) / (n * comb(n - 1, sum(low)))
        ans.append(score)
    return ans


@pytest.mark.parametrize("seed", range(77))
def test_exact_containment(seed):
    rng = np.random.default_rng(seed)
    n = 1 + seed % 4
    k = 1 + seed % 5
    a, b = rng.dirichlet(np.ones(1 + seed % 3), 2)
    if seed % 4 == 0:
        a = np.array([0.5, 0.5])
        b = np.array([0.0, 1.0])
    if seed % 4 == 1:
        a = np.array([0.1, 0.2, 0.3, 0.4])
        b = np.array([0.21, 0.2, 0.42, 0.17])
    p = rng.dirichlet(np.ones(n + 1), size=3)
    p[0] = 1 / (n + 1)
    p[1] = 0.0
    p[1, 0] = 1.0
    d = discounts(k)
    bounds = enclose(p, a, b, d)
    assert bounds.lower.shape == (3, n)
    for j, row in enumerate(p):
        for i, v in enumerate(rational(row, a, b, d)):
            assert int(bounds.lower[j, i]) <= v * UNIT <= int(bounds.upper[j, i])


@pytest.mark.parametrize("seed", range(60))
def test_worst_receipt_using_fractional_ratios(seed):
    rng = np.random.default_rng(10837 + seed)
    n = 1 + seed % 6
    fee = rng.integers(1, 20, n)
    left = rng.integers(0, 20, n) * 2**50
    right = left + rng.integers(0, 4, n) * 2**49
    cap = int(0.53 * fee.sum())

    def action(x):
        order = sorted(range(n), key=lambda i: -Fraction(int(x[i]) ** 2, int(fee[i])))
        np.testing.assert_array_equal(order, ordered(x, fee))
        left = cap
        paid = np.zeros(n, bool)
        for i in order:
            c = int(fee[i])
            if c <= left:
                paid[i] = True
                left -= c
        return paid

    target = action(left)
    always = all(
        np.array_equal(action(np.where(v, right, left)), target) for v in product((0, 1), repeat=n)
    )
    assert sufficient(left, right, fee, cap, target)[0] == always
    assert not sufficient(left, left, fee, cap, ~target)[0]


def test_normalization_and_rounding_error():
    raw = np.array([2**-80, 1.0, 2**-60, 1.25, 2.0])
    actual = normalized(raw)
    for k in range(len(raw)):
        result = vector(raw, k)
        assert sum(result) == UNIT
        assert sum(abs(x * UNIT - y) for x, y in zip(actual, result, strict=True)) < 2 * (
            len(raw) - 1
        )
    assert ordered([1, 2, 4, 0], [1, 4, 16, 1]) == [0, 1, 2, 3]


def test_bad_proof_arrays():
    p = np.array([[0.9, 0.05, 0.05]])
    a = np.array([0.2, 0.8])
    b = np.array([1.0, 0.0])
    d = discounts(1)
    for x in (
        np.array([0.0, 1.0]),
        np.array([np.nan, 1.0]),
        np.array([1e-40, 1.0]),
        np.array([0.5, -0.1]),
    ):
        with pytest.raises(ValueError):
            convert(p, x, b, d)
    with pytest.raises(OverflowError):
        enclose(p, np.array([1e-13, 1.0]), b, d)
    with pytest.raises(ValueError):
        enclose(p, a, b, np.array([1.3]))
    prepared = convert(p, a, b, d)
    with pytest.raises(ValueError):
        extension("harmonic_integer").prices(prepared[0] + UNIT, *prepared[1:])
