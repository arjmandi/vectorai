"""Lossless entropy coding of measured signs with a finite dyadic interval.

The unit interval is left-closed, right-open. The packet carries an integer
sample on a grid with exactly 2**bits points. All interval tests are exact.
"""

PRECISION = 16
TOTAL = 1 << PRECISION


def split_bounds(lo, hi, ones):
    if not 0 < ones < TOTAL or int(ones) != ones or not 0 <= lo < hi:
        raise ValueError("Invalid binary split")
    return (lo << PRECISION) + (hi - lo) * (TOTAL - int(ones))


class Interval:
    def __init__(self, width):
        if not isinstance(width, int) or not 0 <= width <= 524288:
            raise ValueError("Invalid capacity")
        self.width = width
        self.lo = 0
        self.hi = 1
        self.order = 0

    def first(self):
        # Smallest k with k/2**width >= lo/2**order
        offset = self.order - self.width
        if offset <= 0:
            return self.lo << (-offset)
        return -((-self.lo) >> offset)

    def exists(self):
        return (self.first() << self.order) < (self.hi << self.width)

    def observe(self, ones, bit):
        if bit not in (0, 1):
            raise ValueError("Not a binary observation")
        mid = split_bounds(self.lo, self.hi, ones)
        if bit:
            self.lo, self.hi = mid, self.hi << PRECISION
        else:
            self.lo, self.hi = self.lo << PRECISION, mid
        self.order += PRECISION

    def read(self, ones, index):
        if not isinstance(index, int) or not 0 <= index < 1 << self.width:
            raise ValueError("Out of range")
        mid = split_bounds(self.lo, self.hi, ones)
        bit = int((index << (self.order + PRECISION)) >= (mid << self.width))
        self.observe(ones, bit)
        return bit

    def canonical(self, index):
        return self.exists() and self.first() == index

    def spare_bits(self):
        """Unused binary digits estimated from interval width. May be negative."""
        from math import log2

        return self.width - self.order + log2(self.hi - self.lo)
