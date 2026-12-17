"""Integer proof checker for all-query error. Requires no numerical packages.

Nodes and interval brackets are integers on a common scale D. A complement
floor is the exact rational 1/m. Each risk is between two integers / UNIT.
"""

from math import isqrt

D = 2**112 * 10**6
UNIT = 10**100
SIGN = 2**120
DD = D * D


def check(ok):
    if not ok:
        raise ArithmeticError("Uncertified multiscale design")


def endpoints(m, nodes):
    r = isqrt(m)
    check(r > 1 and r * r == m and D % r == 0)
    full = [D // r, *nodes, D]
    check(all(type(q) is int for q in full))
    check(all(x < y for x, y in zip(full[:-1], full[1:], strict=True)))
    return full


def slope(m, nodes, x, power=0):
    """Bounds the derivative in log coordinate, divided by 2 and scaled by SIGN."""
    xx = x * x
    val = (SIGN * DD) // (m * xx - DD) + (-SIGN * xx) // (DD - xx)
    for k in nodes:
        val += (SIGN * x * k) // (xx - k * k)
    if power:
        val += (SIGN * power * x * D) // (xx - DD)
    # Each integer quotient rounded down, including negative terms.
    return val, val + len(nodes) + 2 + int(power > 0)


def power_ratio(n, d, r, up):
    """Directed rounding keeps certification cheap even for a million powers."""
    work = UNIT * 2**120

    def divide(x, y):
        return (x + y - 1) // y if up else x // y

    v = divide(work * n, d)
    z = work
    while r:
        if r & 1:
            z = divide(z * v, work)
        r >>= 1
        if r:
            v = divide(v * v, work)
    return z, work


def enclose(m, nodes, lo, hi, power=0):
    """Lower bound by point evaluation, then bound each separate positive factor above."""
    s = (lo + hi) // 2
    p, q = s * s, hi * hi
    num = (m * p - DD) * (DD - p)
    den = 2 * (m - 1) * p * DD
    up = (m * q - DD) * (DD - lo * lo)
    dn = 2 * (m - 1) * q * DD
    for v in nodes:
        num *= abs(s - v)
        den *= s + v
        u = hi if v < lo else lo
        up *= abs(u - v)
        dn *= u + v
    if power:
        u, v = power_ratio(D - s, D + s, power, False)
        num *= u
        den *= v
        u, v = power_ratio(D - lo, D + lo, power, True)
        up *= u
        dn *= v
    floor = (UNIT * num) // den
    ceil = (UNIT * up + dn - 1) // dn
    check(0 <= floor <= ceil)
    return floor, ceil


def certificate(m, nodes, brackets, power=0):
    """Return rigorous peak intervals. Numerical proposal and proof are independent."""
    check(type(power) is int and power >= 0 and not (nodes and power))
    edges = endpoints(m, nodes)
    check(len(brackets) == len(nodes) + 1)
    results = []
    for a, b, (lo, hi) in zip(edges[:-1], edges[1:], brackets, strict=True):
        check(type(lo) is int and type(hi) is int and a < lo < hi < b)
        check(slope(m, nodes, lo, power)[0] > 0 and slope(m, nodes, hi, power)[1] < 0)
        results.append(enclose(m, nodes, lo, hi, power))
    return results


def scaled(value):
    """Encode a floating point number without decimal rounding."""
    a, b = float(value).as_integer_ratio()
    check(D % b == 0)
    return (a * D) // b


def bracket(m, nodes, seeds, power=0):
    edges = endpoints(m, nodes)
    out = []
    for a, b, start in zip(edges[:-1], edges[1:], seeds, strict=True):
        mag = max(1, start >> 47)
        for _ in range(90):
            lo = max(a + 1, start - mag)
            hi = min(b - 1, start + mag)
            if lo < hi and slope(m, nodes, lo, power)[0] > 0 and slope(m, nodes, hi, power)[1] < 0:
                out.append((lo, hi))
                break
            mag *= 2
        else:
            raise ArithmeticError("Cannot bracket maximum")
    return out


def bounds(m, nodes, brackets, power=0):
    records = certificate(m, nodes, brackets, power)
    return min(r[0] for r in records), max(r[0] for r in records), max(r[1] for r in records)


def power_peak(m, r):
    a, b = endpoints(m, [])
    for _ in range(90):
        z = (a + b) // 2
        if slope(m, [], z, r)[0] > 0:
            a = z
        else:
            b = z
    return bracket(m, [], [(a + b) // 2], r)
