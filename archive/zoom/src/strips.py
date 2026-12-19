"""Solve for all integrated word-budget prices in one score-height circuit."""

from dataclasses import dataclass

import numpy as np

from .native import extension


@dataclass
class Solution:
    coeff: np.ndarray
    prices: np.ndarray
    info: dict

    def value(self, t):
        t = np.asarray(t, "d")
        if not np.isfinite(t).all() or t.min() < 0 or t.max() > 1:
            raise ValueError("Check opening probability")
        a = self.coeff.copy()
        a[1:] *= 2.0
        return np.polynomial.chebyshev.chebval(2 * t - 1, a)

    @property
    def integral(self):
        j = np.arange(0, len(self.coeff), 2, dtype="d")
        return float(self.coeff[0] + 2 * np.sum(self.coeff[2::2] / (1 - j[1:] ** 2)))

    @property
    def gain(self):
        return float(4.0 * self.coeff[1::2].sum())


def solve(keep, skip, values, mass, frozen, direct=False):
    """The first two axes of the law are site and outcome. Single questions only."""
    if np.asarray(frozen).dtype != bool or not isinstance(direct, bool):
        raise ValueError("Check sites or convolution type")
    coeff, prices, info = extension("strips").solve(
        *[np.ascontiguousarray(v, "d") for v in (keep, skip, values, mass)],
        np.ascontiguousarray(frozen, bool),
        direct,
    )
    if not np.isfinite(coeff).all() or not np.isfinite(prices).all():
        raise ArithmeticError("Nonfinite solution")
    return Solution(coeff, prices, info)
