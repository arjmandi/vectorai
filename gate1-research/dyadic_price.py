"""Exact per-record minimum for a specified path in a fixed dyadic code.

This counts the price of retaining every original measurement. A shorter
measurement prefix can still reconstruct the identical contextual vectors.
"""

from sign_interval import Interval


def price(interval, scale=8):
    if not isinstance(interval, Interval) or not isinstance(scale, int) or scale < 1:
        raise ValueError("Invalid grid")

    def available(n):
        exponent = scale * n
        k = -((-(interval.lo << exponent)) >> interval.order)
        return k, (k << interval.order) < (interval.hi << exponent)

    low = -1
    high = (interval.order + scale - 1) // scale
    while high - low > 1:
        mid = (low + high) // 2
        if available(mid)[1]:
            high = mid
        else:
            low = mid
    k, fits = available(high)
    if not fits or (high and available(high - 1)[1]):
        raise ArithmeticError("Incorrect grid boundary")
    return high, k
