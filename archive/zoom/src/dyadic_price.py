"""Store the exact crossing decisions for binary64 price queries.

Thresholds point upward because equality always buys the less costly view.
No log or exponent is evaluated at query time.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import inf, ldexp, nextafter
from operator import index

import numpy as np


def ceil_unit(value, shift):
    """Smallest binary64 >= value/2**shift, in [0,1], including subnormals."""
    n, k = index(value), index(shift)
    if k < 0 or n < 0 or n > 1 << k:
        raise ValueError("Check dyadic probability")
    trim = max(0, n.bit_length() - 53, k - 1074)
    mantissa = ((n - 1) >> trim) + 1
    return ldexp(float(mantissa), trim - k)


def ceil_fraction(x):
    y = float(x)
    return nextafter(y, inf) if Fraction(y) < x else y


def checked_price(value):
    a = np.asarray(value)
    if a.dtype.kind != "f" or a.dtype.itemsize > 8 or not np.all(np.isfinite(a) & (a >= 0)):
        raise ValueError("Use finite, nonnegative binary floating-point prices")
    return a.astype(float, copy=False)


@dataclass(frozen=True)
class PriceBook:
    n: int
    order: np.ndarray
    ends: np.ndarray
    costs: np.ndarray
    keys: np.ndarray
    fallbacks: int

    @property
    def nbytes(self):
        return sum(x.nbytes for x in (self.order, self.ends, self.costs, self.keys))

    def indices(self, prices):
        """Validates binary16/32/64 prices and returns positions in the display sequence."""
        x = checked_price(prices)
        return len(self.keys) - np.searchsorted(self.keys, x, side="right")

    def locate(self, price):
        if type(price) is int and price >= 0:
            return 0 if price else len(self.keys)
        x = self.indices(price)
        if np.ndim(x):
            raise ValueError("Use indices for a collection of prices")
        return int(x)

    def at(self, view):
        k = index(view)
        if not 0 <= k < len(self.ends):
            raise IndexError("Unknown view")
        mask = np.zeros(self.n, bool)
        mask[self.order[: self.ends[k]]] = True
        return mask

    def open(self, price):
        return self.at(self.locate(price))

    def change(self, source, destination):
        left, right = sorted((index(source), index(destination)))
        if left < 0 or right >= len(self.ends):
            raise IndexError("Unknown view")
        return self.order[self.ends[left] : self.ends[right]]


def encode(plan):
    """Export a compact index, using exact products only if the enclosure straddles a key."""
    keys = np.empty(len(plan.lower), float)
    count = 0
    for i, (lbound, ubound) in enumerate(zip(plan.lower, plan.upper, strict=True)):
        lo = ceil_unit(lbound, plan.shift)
        hi = ceil_unit(ubound, plan.shift)
        if lo != hi:
            count += 1
            hi = ceil_fraction(plan.exact(i))
        keys[-i - 1] = hi
    if not ((keys > 0).all() and (keys[:-1] <= keys[1:]).all()):
        raise ArithmeticError("Nonpositive or decreasing price key")
    n = len(plan.prob)
    kind = np.int32 if n < 2**31 else np.int64
    arrays = plan.order.astype(kind), plan.ends.astype(kind), plan.costs.copy(), keys
    for a in arrays:
        a.setflags(write=False)
    return PriceBook(n, *arrays, count)


def verify(plan, book):
    """Use a separate arithmetic check that predecessor < threshold <= key."""
    if (
        len(plan.prob) != book.n
        or len(plan.lower) != len(book.keys)
        or not np.array_equal(plan.order, book.order)
        or not np.array_equal(plan.ends, book.ends)
        or not np.array_equal(plan.costs, book.costs)
        or (book.keys[:-1] > book.keys[1:]).any()
    ):
        raise ArithmeticError("Price book and certificate are inconsistent")
    count = 0
    for i, x in enumerate(reversed(book.keys.tolist())):
        previous = nextafter(x, 0.0)
        num, den = x.as_integer_ratio()
        before, under = previous.as_integer_ratio()
        if (before << plan.shift) < plan.lower[i] * under and plan.upper[i] * den <= (
            num << plan.shift
        ):
            continue
        count += 1
        exact = plan.exact(i)
        if not Fraction(previous) < exact <= Fraction(x):
            raise ArithmeticError(f"Incorrect crossing {i}")
    return count
