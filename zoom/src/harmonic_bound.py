"""A priori Gaussian error when only some of the competitors can change rank."""

from functools import lru_cache
from math import comb

import numpy as np

from .brush import basis, gauss
from .discount_curve import discounts
from .harmonic import Prices


def conditional(k, r, n):
    """Absolute discount error at each initial count h and realized mover count j.

    Take the maximum over feasible upward/downward splits. This is a calculation
    on a finite list of count laws, independent of any question or ranking label.
    """
    disc = np.zeros(n + 1)
    d = discounts(k)
    disc[: min(k, n + 1)] = d[: n + 1]
    bank = np.zeros((n + 1, n + 1))
    t, w = gauss(r)
    for count in range(2 * r, n + 1):
        err = w @ basis(t, count + 1) - 1.0 / (count + 1)
        scale = err / np.array([comb(count, j) for j in range(count + 1)], dtype=float)
        for rises in range(count + 1):
            falls = count - rises
            up = np.arange(rises + 1)
            down = np.arange(falls + 1)[:, None]
            u = np.array([comb(rises, int(x)) for x in up], dtype=float)
            v = np.array([comb(falls, int(x)) for x in range(falls + 1)], dtype=float)
            mult = scale[up + down] * u * v[:, None]
            coeff = np.bincount(
                (falls + up - down).ravel(), weights=mult.ravel(), minlength=count + 1
            )
            windows = np.lib.stride_tricks.sliding_window_view(disc, count + 1)
            ix = slice(falls, n - rises + 1)
            bank[ix, count] = np.maximum(bank[ix, count], np.abs(windows @ coeff))
    return bank


def majorant(bank):
    """Increasing, convex upper bound in the total number of moving rivals."""
    top = bank.copy()
    last = np.zeros(len(top))
    for j in range(1, len(top)):
        last = np.maximum(last, top[:, j] - top[:, j - 1])
        top[:, j] = top[:, j - 1] + last
    return top


@lru_cache(maxsize=32)
def binomial(m, levels):
    x = np.arange(levels + 1) / levels
    return basis(x, m)


@lru_cache(maxsize=32)
def envelope(m, k, r, levels=1024, mode="rank"):
    """Height-independent precomputation reused for the whole queue."""
    if type(levels) is not int or not 1 <= levels <= 65536 or not 2 <= m <= 64:
        raise ValueError("Check count and resolution")
    bank = conditional(k, r, m - 1)
    if mode == "count":
        bank[:] = bank.max(axis=0)
    elif mode != "rank":
        raise ValueError("Check envelope type")
    risk = majorant(bank) @ binomial(m, levels).T
    # Maximum between the two possible rival counts, h and h-1.
    idx = np.arange(m + 1)
    ceiling = np.maximum(risk[np.maximum(0, idx - 1)], risk[np.minimum(m - 1, idx)])
    result = np.minimum(ceiling, bank.max())
    result.setflags(write=False)
    return result


class Limited:
    """Approximate prices with a real-arithmetic bound and a numerical allowance."""

    def __init__(self, width, a, b, count, k=10, *, mode="rank", levels=1024, pad=2e-12):
        self.base = Prices(width, a, b, count, k)
        if count * 2 >= width or not np.isfinite(pad) or pad < 0:
            raise ValueError("Use a coarse rule and a nonnegative guard")
        self.pad = pad
        self.mode = mode
        self.lut = np.empty((0, 0)) if mode == "basis" else envelope(width, k, count, levels, mode)

    def estimate(self, p):
        from .conserve import matrix

        prior = matrix(p, self.base.width)
        if self.mode == "basis":
            prices = self.base(p)
            error = self.base.radius(p)
        else:
            prices, error = self.base.solver.bounded(prior, self.lut)
            error = np.minimum(self.base.radius(p), error)
        if not (np.isfinite(prices).all() and np.isfinite(error).all()) or np.min(error) < -2e-12:
            raise ArithmeticError("Invalid computed enclosure")
        cap = prior * self.base.tv
        return np.clip(prices, 0.0, cap), np.maximum(0.0, error) + self.pad

    def box(self, p):
        centre, radius = self.estimate(p)
        return centre, np.maximum(0.0, centre - radius), np.minimum(p[:, :-1], centre + radius)
