from fractions import Fraction as F

import numpy as np
import pytest

from src.native import extension
from src.strand import (
    P,
    Q,
    conductance,
    enclose,
    fractions,
    minimum,
    power,
    reflected,
    root,
    unseen,
)


def green(n, c, q):
    # Solve A x = e_q by exact Gaussian elimination. x is row q by symmetry.
    a = [[F(0)] * (n + 1) for _ in range(n)]
    for i in range(n):
        a[i][-1] = F(i == q)
        a[i][i] = F(1)
        if i:
            a[i][i] += c
            a[i - 1][i - 1] += c
            a[i][i - 1] -= c
            a[i - 1][i] -= c
    for i in range(n):
        a[i] = [x / a[i][i] for x in a[i]]
        for k in range(n):
            if k != i and a[k][i]:
                a[k] = [x - a[k][i] * y for x, y in zip(a[k], a[i], strict=True)]
    return [row[-1] for row in a]


@pytest.mark.parametrize("mode", [2, 3])
def test_constants(mode):
    a, b, u = extension("strand").base(mode)
    c = conductance(mode)
    assert c * (P - a) ** 2 - P * a > 0 > c * (P - b) ** 2 - P * b
    assert b == a + 1 and root(mode, 64) == (a, b)
    assert u == (4 * P * Q + P - b - 1) // (P - b) < P
    assert 4 * Q + (u * b + P - 1) // P <= u
    for k in (0, 1, 2, 7, 1523, 65535, 2**40):
        lower, h = power(mode, k, 80)
        x, y = power(mode, k, 256)
        assert 0 <= lower << 176 <= x <= y <= h << 176 <= 1 << 256


@pytest.mark.parametrize("mode", [2, 3])
@pytest.mark.parametrize("n", [1, 2, 3, 7, 12, 16])
def test_finite_ends(mode, n):
    anchors = extension("stride").sample(n, mode, np.arange(n))[:, 2]
    for j in sorted({0, n // 2, n - 1}):
        w = green(n, conductance(mode), j)
        assert sum(w) == 1 and min(w) > 0
        z = sum(v * F(float(t)) for v, t in zip(w, anchors, strict=True))
        for left in range(j + 1):
            for right in range(j, n):
                low, high = unseen(n, mode, j, left, right)
                assert low <= 1 - sum(w[left : right + 1]) <= high
        for eps in (0.99, 0.8, 0.42, 1e-2, 1e-6, 1e-12):
            r = minimum(n, mode, j, eps)

            def possible(radius, w=w, eps=eps, j=j):
                return 1 - sum(w[max(0, j - radius) : j + 1 + radius]) <= F(eps)

            assert possible(r) and (r == 0 or not possible(r - 1))
        for r in (0, 1, n - 1, n, 4 * n + 3):
            values, count, raw = reflected(n, mode, np.array([j]), r)
            lower, h = fractions(mode, raw[0])
            assert lower <= z <= h
            lo, hi, mid, err = values[0]
            assert F(lo) <= lower <= h <= F(hi)
            assert abs(F(mid) - z) <= F(err)
            assert count[0] == min(n, j + r + 1) - max(0, j - r)


@pytest.mark.parametrize("mode,r,n", [(2, 65536, 17), (3, 33554432, 7)])
def test_high_resolution(mode, r, n):
    j = n // 2
    u = extension("stride").sample(n, mode, np.arange(n))[:, 2]
    weight = green(n, conductance(mode), j)
    z = sum(v * F(float(x)) for v, x in zip(weight, u, strict=True))
    values, count, v = reflected(n, mode, np.array([j]), r)
    assert count[0] == n
    lo, hi, mid, err = values[0]
    assert err < 1e-12
    assert F(lo) <= z <= F(hi) and abs(F(mid) - z) <= F(err)
    assert tuple(values[0]) == enclose(mode, v[0])


def test_sanity():
    for mode, n, r, ids in [
        (1, 3, 1, [0]),
        (2, 0, 1, [0]),
        (2, 2, -1, [0]),
        (3, 3, 0, [3]),
        (2, 3, 3, []),
    ]:
        with pytest.raises(ValueError):
            reflected(n, mode, np.array(ids, dtype="i8"), r)
    with pytest.raises(ValueError):
        unseen(15, 2, 3, 4, 5)
