"""Outward integer bounds for a fixed, finite attention equation. No BLAS or libm math."""

from functools import lru_cache
from math import isqrt

import numpy as np

P = 23
S = 1 << P
E = 1 << 28
J = 1 << 12
SAT = 32 * S
LIMIT = (1 << 63) - 1


def mag(x):
    return int(np.max(np.abs(x), initial=0))


def guard(x):
    if not 0 <= x <= LIMIT:
        raise OverflowError("Integer envelope exceeds signed int64")


def ceil(x, d):
    return -((-x) // d)


def mul(a, b):
    guard(mag(a) * mag(b))
    return a * b


def plus(*terms):
    guard(sum(map(mag, terms)))
    return sum(terms)


def total(x, axis):
    guard(x.shape[axis] * mag(x))
    return x.sum(axis=axis)


def dot(a, b):
    if a.ndim != 2 or b.ndim != 2 or a.dtype != np.int64 or b.dtype != np.int64:
        raise ValueError("Expected integer matrices")
    guard(mag(total(np.abs(a), 1)) * mag(b))
    return a @ b


def point(x):
    """Treat finite stored binary scalars as exact constants."""
    a = np.asarray(x, dtype="f8")
    if not np.isfinite(a).all() or np.max(np.abs(a)) >= 2**25:
        raise ValueError("Expected bounded finite parameters")
    b = a * S
    return Box(np.floor(b).astype("i8"), np.ceil(b).astype("i8"))


def fraction(a, d):
    if d <= 0:
        raise ValueError("Nonpositive divisor")
    return Box((a * S) // d, ceil(a * S, d))


class Box:
    def __init__(self, lo, h):
        self.l = np.asarray(lo, dtype="i8")
        self.h = np.asarray(h, dtype="i8")
        if self.l.shape != self.h.shape or (self.l > self.h).any():
            raise ValueError("Invalid endpoints")
        if (self.l < -LIMIT).any():
            raise OverflowError

    def __getitem__(self, k):
        return Box(self.l[k], self.h[k])

    @property
    def T(self):
        return Box(self.l.T, self.h.T)

    def center(self):
        c = plus(self.l, self.h) // 2
        return c, plus(self.h, -c)

    def __neg__(self):
        return Box(-self.h, -self.l)

    def __add__(self, y):
        return Box(plus(self.l, y.l), plus(self.h, y.h))

    def __sub__(self, y):
        return self + (-y)

    def __matmul__(self, y):
        a, b = self.center()
        c, d = y.center()
        value = dot(a, c)
        err = plus(dot(b, np.maximum(-y.l, y.h)), dot(np.abs(a), d))
        return Box(plus(value, -err) // S, ceil(plus(value, err), S))

    def __mul__(self, y):
        values = [mul(x, z) for x in (self.l, self.h) for z in (y.l, y.h)]
        return Box(np.minimum.reduce(values) // S, ceil(np.maximum.reduce(values), S))

    def div(self, d):
        if np.any(np.asarray(d) <= 0):
            raise ValueError("Nonpositive divisor")
        return Box(self.l // d, ceil(self.h, d))

    def reduce(self, axis=0):
        return Box(total(self.l, axis), total(self.h, axis))

    def tanh(self):
        def ends(z):
            lo, hi = expneg(mul(2, np.abs(z)))
            small = mul(S, E - hi) // (E + hi)
            large = ceil(mul(S, E - lo), E + lo)
            return np.where(z >= 0, small, -large), np.where(z >= 0, large, -small)

        return Box(ends(self.l)[0], ends(self.h)[1])


def scale():
    # 7/(10*sqrt(96)). Widen by one unit for binary evaluation of 0.7.
    b = isqrt((49 * S * S) // 9600)
    return Box(b - 1, b + 2)


@lru_cache(maxsize=1)
def _table():
    """Bounds for exp(-z/S) using the alternating series at 1/S and exact integer powers."""
    A = 1 << 90
    lo = A - A // S + A // (2 * S * S) - ceil(A, 6 * S**3)
    hi = A - A // S + A // (2 * S * S)

    def powers(a, b, n):
        lo = h = A
        out = []
        for i in range(n + 1):
            out.append((lo // (A // E), ceil(h, A // E)))
            if i < n:
                lo, h = lo * a // A, ceil(h * b, A)
        return np.array(out, dtype="i8").T, lo, h

    low, a, b = powers(lo, hi, J)
    high, _, _ = powers(a, b, SAT // J)
    return high, low


def expneg(z):
    """Integer endpoints in units of 1/E enclosing exp(-z/S) at nonnegative integer z."""
    a = np.asarray(z)
    if a.dtype != np.int64 or np.any(a < 0):
        raise ValueError("Nonnegative int64 input required")
    high, low = _table()
    i, j = np.divmod(np.minimum(a, SAT), J)
    # Both factors in [0,E], so the product fits in 56 bits plus the high bit.
    lo = (high[0, i] * low[0, j]) // E
    hi = ceil(high[1, i] * low[1, j], E)
    return np.where(a > SAT, 0, lo), hi


def weights(logits, valid):
    """Weight interval in 1/E units with a common constant shift per recipient."""
    if not valid.any(1).all():
        raise ValueError("No allowed alternatives")
    c = np.where(valid, logits.h, -LIMIT).max(1)[:, None]
    lo = expneg(np.where(valid, plus(c, -logits.l), 0))[0]
    hi = expneg(np.where(valid, plus(c, -logits.h), 0))[1]
    return np.where(valid, lo, 0), np.where(valid, hi, 0)


def ratio(lo, h, u, v):
    """Outward endpoints for [lo,h]/[u,v] with strictly positive denominator."""
    if np.any(u <= 0) or np.any(u > v):
        raise ValueError("Denominator interval includes zero or is reversed")
    return Box(lo // np.where(lo < 0, u, v), ceil(h, np.where(h < 0, v, u)))


def softmax(logits, valid):
    lo, h = weights(logits, valid)
    return ratio(mul(lo, S), mul(h, S), total(lo, 1)[:, None], total(h, 1)[:, None])


def attend(logits, valid, value):
    lo, h = weights(logits, valid)
    small = plus(dot(lo, np.maximum(value.l, 0)), dot(h, np.minimum(value.l, 0)))
    large = plus(dot(h, np.maximum(value.h, 0)), dot(lo, np.minimum(value.h, 0)))
    return ratio(small, large, total(lo, 1)[:, None], total(h, 1)[:, None])
