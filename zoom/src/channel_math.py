"""Integer enclosures for exp(-x) and log(x). Endpoint unit is 2**-192."""

from functools import lru_cache

BITS = 192
UNIT = 1 << BITS
STEPS = 84
TERMS = 28


def ceiling(n, d):
    return -(-n // d)


@lru_cache(maxsize=16384, typed=True)
def decay(n, d):
    """Bounds for exp(-n/d) by monotone powers on either side."""
    if type(n) is not int or type(d) is not int or n < 0 or d <= 0:
        raise ValueError("Supply a nonnegative rational")
    anchor = d << STEPS
    lo = max(0, ((anchor - n) << BITS) // anchor)
    hi = ceiling(anchor << BITS, anchor + n)
    for _ in range(STEPS):
        lo = (lo * lo) >> BITS
        hi = (hi * hi + UNIT - 1) >> BITS
    return lo, hi


def core(n, d):
    """Positive series for log on [1,2], with an explicit tail."""
    if not 0 < d <= n <= 2 * d:
        raise ValueError("Argument outside the reduced range")
    if n == d:
        return 0, 0
    lo = ((n - d) << BITS) // (n + d)
    hi = ceiling((n - d) << BITS, n + d)
    low_square = (lo * lo) >> BITS
    high_square = (hi * hi + UNIT - 1) >> BITS
    a = b = 0
    for j in range(1, 2 * TERMS, 2):
        a += lo // j
        b += ceiling(hi, j)
        lo = (lo * low_square) >> BITS
        hi = (hi * high_square + UNIT - 1) >> BITS
    # The unrounded next power is at most hi/UNIT.  2/(1-h*h) <= 9/4.
    return 2 * a, 2 * b + ceiling(9 * hi, 4 * (2 * TERMS + 1))


LOG2_LO, LOG2_HI = core(2, 1)


@lru_cache(maxsize=32768, typed=True)
def natural(n, d):
    """Bounds for log(n/d) with arbitrary positive integer inputs."""
    if type(n) is not int or type(d) is not int or n <= 0 or d <= 0:
        raise ValueError("Supply a positive rational")
    power = n.bit_length() - d.bit_length()
    if power < 0:
        n <<= -power
    else:
        d <<= power
    if n < d:
        power -= 1
        n <<= 1
    a, b = core(n, d)
    if power >= 0:
        return a + power * LOG2_LO, b + power * LOG2_HI
    return a + power * LOG2_HI, b + power * LOG2_LO


def rounded(value, places):
    """Format an integral count of 10**-places units without using floats."""
    sign = "-" if value < 0 else ""
    left, right = divmod(abs(value), 10**places)
    return f"{sign}{left}.{right:0{places}d}"
