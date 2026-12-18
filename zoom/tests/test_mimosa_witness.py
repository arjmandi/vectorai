"""Exact interval arithmetic certificate for THEORY §1026. Uses only Python's standard library."""

from fractions import Fraction
from math import factorial, isqrt

K = 10**36
PAIRS = [(a, b) for a in range(4) for b in range(5, 9)]
CONDITIONED = [
    0,
    -2295,
    4375,
    -2080,
    740,
    3606,
    -8721,
    4375,
    -1755,
    444,
    3606,
    -2295,
    1015,
    -1755,
    740,
    0,
]
HALVES = [0, -3, 7, -4, 2, 0, -9, 7, -3, 6, 0, -3, 1, -3, 2, 0]


def rows(which):
    for a, b in PAIRS:
        n = b - a
        u = isqrt(K * K // n)
        assert n * u**2 <= K**2 < n * (u + 1) ** 2
        approx = Fraction(u, K)
        target = Fraction(9 - a - b, n) * approx
        q = [int(a == i) for i in range(4)] + [int(b == j) for j in range(5, 9)]
        if which == "conditioned":
            r = [Fraction(x, n**2 + 576) for x in q]
        elif which == "halves":
            r = [Fraction(x, n) for x in q]
            r += [Fraction(int(a + b == i), n) for i in range(5, 12)]
        else:
            assert which == "scaled"
            q = q[:-1]
            r = [x * approx for x in q]
        yield [*q, *r, target]


def test_two_linear_obstructions():
    for kind, cert, lower, upper in (
        ("conditioned", CONDITIONED, 43, 44),
        ("halves", HALVES, Fraction(7, 1000), Fraction(8, 1000)),
    ):
        result = [
            sum(x * w for x, w in zip(col, cert, strict=True))
            for col in zip(*rows(kind), strict=True)
        ]
        assert all(x == 0 for x in result[:-1])
        error = Fraction(sum(map(abs, cert)), K)
        assert lower < result[-1] - error and result[-1] + error < upper


def determinant(matrix):
    a = [[Fraction(x) for x in row] for row in matrix]
    n = len(a)
    out = Fraction(1)
    for i in range(n):
        k = next(j for j in range(i, n) if a[j][i])
        if i != k:
            a[i], a[k] = a[k], a[i]
            out *= -1
        out *= a[i][i]
        for j in range(i + 1, n):
            factor = a[j][i] / a[i][i]
            for t in range(i, n):
                a[j][t] -= factor * a[i][t]
    return out


def test_separation_from_unoriented_scaled_scores():
    matrix = list(rows("scaled"))[1:]
    assert len(matrix) == 15
    assert all(len(row) == 15 and max(map(abs, row)) <= 1 for row in matrix)
    assert all(abs(9 - a - b) <= b - a for a, b in PAIRS)
    # Each signed product in the determinant changes by at most 15/K.
    error = Fraction(factorial(15) * 15, K)
    value = determinant(matrix)
    assert Fraction(-859, 10**19) < value - error
    assert value + error < Fraction(-857, 10**19)
