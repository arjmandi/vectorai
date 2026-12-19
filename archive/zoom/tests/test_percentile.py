from fractions import Fraction as F
from itertools import product
from math import comb

import numpy as np
import pytest

from src.percentile import TAILS, binomial, bounds, pooled, q120


@pytest.mark.parametrize("seed", range(28))
def test_exact_resamples(seed):
    rng = np.random.default_rng(seed)
    n = 1 + seed % 5
    values = [F(int(z), 31) for z in rng.integers(-14, 17, size=n)]
    all_means = [pooled(x) for x in product(values, repeat=n)]
    assert len(all_means) == n**n
    true = [q120(all_means, p) for p in TAILS]
    for g in (1, 9, 31, 50, 100):
        b = bounds(values, g)
        nonpositive = sum(v <= 0 for v in all_means)
        assert b.strict <= nonpositive <= b.weak
        for a, x, c in zip(b.lower, true, b.upper, strict=True):
            assert a <= x <= c and c - a < F(1, g)
            if g == 31:
                assert a == x == c
        assert b.draws == n**n


@pytest.mark.parametrize("n", range(1, 21))
@pytest.mark.parametrize("z", range(8))
def test_binomial(n, z):
    p = F(z, 7)
    for k in range(-1, n + 1):
        assert binomial(k, n, p) == sum(
            comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(k + 1)
        )


@pytest.mark.parametrize("n", range(1, 20))
def test_counts_larger_than_u64(n):
    v = [F(1, 2)] * n
    x = bounds(v)
    assert x.lower == x.upper == (F(1, 2),) * 4
    assert x.strict == x.weak == 0 and x.finite() == (1, 1)
    y = bounds([-t for t in v])
    assert y.strict == y.weak == n**n and y.finite() == (0, 0)


def test_ties_and_failures():
    assert q120([0, 2], 60) == 1
    assert q120([0, 2], 120) == 2
    assert q120([0, 2], 1) == F(1, 60)
    b = bounds([F(0), F(0), F(0)])
    assert b.strict == 0 and b.weak == 27
    assert b.finite() == (0, 1)
    for bad in ([F(1)] * 20, [], [F(3)], [0.2]):
        with pytest.raises(ValueError):
            bounds(bad)
    with pytest.raises(ValueError):
        binomial(4, -1, F(1))
    with pytest.raises(ValueError):
        pooled([])
    with pytest.raises(ValueError):
        q120([], 3)
