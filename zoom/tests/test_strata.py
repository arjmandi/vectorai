from dataclasses import replace
from fractions import Fraction as F
from itertools import combinations

import numpy as np
import pytest

from src.native import extension
from src.strand import conductance, root
from src.strata import P, best, compare, pair, plan, read_window


def exact(n, c, j):
    # Second differences in the Green row are given by its mass away from the impulse.
    left = [F(1)]
    for i in range(1, n):
        prev = left[-2] if i > 1 else left[-1]
        left.append(2 * left[-1] - prev + left[-1] / c)
    w = [left[min(i, j)] * left[n - 1 - max(i, j)] for i in range(n)]
    w = [v / sum(w) for v in w]
    for i, x in enumerate(w):
        assert x + c * (2 * x - w[max(0, i - 1)] - w[min(n - 1, i + 1)]) == int(i == j)
    return w


@pytest.mark.parametrize("mode", [2, 3])
@pytest.mark.parametrize("n", list(range(1, 10)))
def test_subsets(n, mode):
    c = conductance(mode)
    inputs = extension("stride").sample(n, mode, np.arange(n))[:, 2]
    for j in range(n):
        weights = exact(n, c, j)
        vals = [x * F(float(y)) for x, y in zip(weights, inputs, strict=True)]
        maxima = [F(0)]
        for k in range(1, n + 1):
            a, b = best(n, mode, j, k)
            best_known = max(sum(s) for s in combinations(weights, k))
            assert best_known == sum(weights[a : b + 1])
            maxima.append(best_known)
        for t in (F(15, 16), F(2, 3) + F(1, 1000), F(5, 16), F(1, 12), F(1, 10000)):
            p = plan(n, mode, j, t)
            assert p.count == next(k for k, v in enumerate(maxima) if v >= 1 - t)
            assert 1 - maxima[p.count] <= p.upper <= t < p.lower <= 1 - maxima[p.count - 1]
            lo, hi = read_window(p)
            chosen = sum(vals[p.left : p.right + 1])
            miss = 1 - maxima[p.count]
            assert lo <= chosen - miss <= sum(vals) <= chosen + miss <= hi
            assert hi - lo <= 2 * miss + F(1, 1 << 52)
        for i, k in combinations(range(n), 2):
            assert compare(n, mode, j, i, k) == int(weights[i] > weights[k]) - int(
                weights[i] < weights[k]
            )


def test_integer_product():
    op = extension("strata")
    rng = np.random.default_rng(16)
    for t in range(1024):
        x = (1 << 119) - 1 if t < 4 else int.from_bytes(rng.bytes(15), "big") >> 1
        y = [0, 1, P - 1, P][t] if t < 4 else int.from_bytes(rng.bytes(12), "big")
        assert pair(op.multiply(*divmod(x, 2**64), *divmod(y, 2**64))) == x * y // P


@pytest.mark.parametrize("mode", [2, 3])
def test_exact_recurrence(mode):
    op = extension("strata")
    r = root(mode, 96)[0]
    n = 2**50 + 1
    j = 2**43 - 76
    a, b = j - 4027, j + 8292
    raw = op.window(n, j, a, b, *divmod(r, 1 << 64), True, True)
    bits = extension("stride").sample(n, mode, np.arange(a, b + 1))[:, 2]
    for row, s in zip(raw, (bits[: j - a + 1], bits[j - a + 1 :][::-1]), strict=True):
        f = g = 0
        w = P
        for v in s:
            term = int((1 + v) * 32768)
            f = term * (1 << 81) + f * r // P
            g += term * w // 32768
            w = w * r // P
        assert f == pair(row[:2]) and g == pair(row[2:])


def test_too_little_and_invalid():
    p = plan(100, 2, 47, 0.2)
    with pytest.raises(ArithmeticError):
        replace(p, left=p.left + 1).audit()
    with pytest.raises(ArithmeticError):
        replace(p, lower=p.upper).audit()
    with pytest.raises(ArithmeticError):
        plan(100, 1, 7, 0.01)
    with pytest.raises(ValueError):
        extension("strata").window(7, 3, 1, 8, 2, 3, False, False)
