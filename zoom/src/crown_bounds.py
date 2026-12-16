"""Positive interval arithmetic for endpoint log scores that are small integers."""

from fractions import Fraction
from functools import lru_cache


@lru_cache(maxsize=256)
def exponential(x, scale):
    if not isinstance(x, int) or abs(x) > 64 or not isinstance(scale, int) or scale < 1:
        raise ValueError("Check integral log score and positive scale")
    if x == 0:
        return scale, scale
    a = abs(x)
    term = total = Fraction(1)
    n = 0
    while True:
        n += 1
        term *= Fraction(a, n)
        total += term
        if n + 2 <= a:
            continue
        tail = term * Fraction(a, n + 1) / (1 - Fraction(a, n + 2))
        if tail * scale < 1:
            break
    lo, hi = total, total + tail
    if x < 0:
        lo, hi = 1 / hi, 1 / lo
    return (lo * scale) // 1, -((-hi * scale) // 1)


def side(opens, closes, scale, high):
    f = [scale, 0, 0, 0]
    active = [0, 0, 0, 0]
    out = []
    rounding = (scale - 1) if high else 0
    for a, b in zip(opens, closes, strict=True):
        u = exponential(a, scale)[int(high)]
        v = exponential(b, scale)[int(high)]
        row = [(p * u + rounding) // scale for p in f]
        out.append(row)
        for k, r in enumerate(row):
            active[k] += r
            f[min(k + 1, 3)] += (active[k] * v + rounding) // scale
    return out, f


def weights(s, t, scale, high):
    left, z = side(s, t, scale, high)
    right, k = side(t[::-1], s[::-1], scale, high)
    f = min if high else max
    return left, right[::-1], [f(a, b) for a, b in zip(z, k, strict=True)]


def lookup(s, t, scale):
    """Enclose uniform distributions on *classes*, not on all paths."""
    if len(s) != len(t) or len(s) < 3:
        raise ValueError("Need three feasible classes")
    lo, rlo, zlo = weights(s, t, scale, False)
    hi, rhi, zhi = weights(s, t, scale, True)
    if min(zlo) <= 0:
        raise ArithmeticError("Increase precision to enclose all positive masses")
    if any(v > u for v, u in zip(zlo, zhi, strict=True)):
        raise ArithmeticError("Inconsistent totals")

    def score(i, j):
        if not 0 <= i <= j < len(s):
            raise ValueError("Illegal source interval")
        lower = upper = 0
        for a in range(4):
            for b in range(4):
                c = min(a + b + 1, 3)
                lower += (lo[i][a] * rlo[j][b]) // (3 * zhi[c])
                d = 3 * zlo[c]
                upper += (hi[i][a] * rhi[j][b] + d - 1) // d
        if lower > upper:
            raise ArithmeticError("Broken enclosure")
        return lower, upper

    return score


def leading(s, t, scale):
    score = lookup(s, t, scale)
    rank = sorted(
        ((*score(i, j), i, j) for i in range(len(s)) for j in range(i, len(s))), reverse=True
    )
    lo, hi, i, j = rank[0]
    second = max(y for _, y, _, _ in rank[1:])
    first = score(0, 0)
    last = score(len(s) - 1, len(s) - 1)
    return dict(
        n=len(s),
        pairs=len(rank),
        i=i,
        stop=j + 1,
        unique=int(lo > second),
        width=(hi - lo) / scale,
        gap_lo=(lo - second) / scale,
        gap_hi=(hi - rank[1][0]) / scale,
        initial_minus_final_low=(first[0] - last[1]) / scale,
        initial_minus_final_high=(first[1] - last[0]) / scale,
        scale=scale,
        best_low=lo,
        best_high=hi,
        other_high=second,
    )
