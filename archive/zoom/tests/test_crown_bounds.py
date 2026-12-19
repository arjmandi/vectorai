from decimal import Decimal, localcontext

import numpy as np
import pytest

from experiments.tally_audit import paths
from src.crown_bounds import exponential, leading, lookup


@pytest.mark.parametrize("x", [-64, -28, -17, -1, 0, 1, 13, 64])
def test_exponential_bounds(x):
    with localcontext() as c:
        c.prec = 180
        u = Decimal(x).exp()
        for scale in (10**40, 10**120):
            a, b = exponential(x, scale)
            assert a <= u * scale <= b and b - a <= 2


@pytest.mark.parametrize("seed", range(28))
def test_interval_field(seed):
    with localcontext() as c:
        c.prec = 160
        n = 3 + seed % 5
        a, b = np.random.default_rng(seed).integers(-5, 5, (2, n)).tolist()
        items = paths(n)
        mass = [Decimal(sum(a[i] + b[j] for i, j in seq)).exp() for seq in items]
        idx = [min(len(seq), 3) for seq in items]
        total = [sum(t for t, x in zip(mass, idx, strict=True) if x == k) for k in range(4)]
        weights = [m / (3 * total[h]) for m, h in zip(mass, idx, strict=True)]
        scale = 10**54
        score = lookup(a, b, scale)
        for i in range(n):
            for j in range(i, n):
                ref = sum(v for seq, v in zip(items, weights, strict=True) if (i, j) in seq)
                lo, hi = score(i, j)
                assert lo <= scale * ref <= hi
        r = leading(a, b, scale)
        assert r["gap_hi"] >= r["gap_lo"] and r["width"] < 1e-39


def test_bad_calls():
    with pytest.raises(ValueError):
        exponential(77, 1)
    with pytest.raises(ValueError):
        exponential(0.05, 10)
    with pytest.raises(ValueError):
        lookup([1], [1], 100)
    with pytest.raises(ArithmeticError):
        lookup([-64] * 4, [-64] * 4, 10)
    with pytest.raises(ValueError):
        lookup([0] * 3, [0] * 3, 1000)(1, 0)
