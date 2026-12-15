"""Advance estimates for completing a set of sources with a limited number of reviews.

A row contains positive relative odds w_j, two conditional probability laws
p_j(response|unmarked), r_j(response|marked), and a probability table pi[t,h].
Here t is the number of sources needed and h is the number in the shortlist.
Inputs are forecasts, never observed relevance, count or review outcomes.
"""

from dataclasses import dataclass

import numpy as np

from .allowance import SCALE, choose
from .native import extension


def coefficients(w, pi):
    """Normalized complete and fractional reward coefficients for h=1,...,m."""
    if w.ndim != 2 or not w.size or w.shape[1] > 64 or not np.isfinite(w).all():
        raise ValueError("Check prior dimensions")
    if w.min() < 1e-14 or w.max() > 1e14:
        raise ValueError("Use finite, well-scaled positive odds")
    m = pi.shape[1] - 1 if pi.ndim == 3 else 0
    if (
        not 1 <= m <= min(w.shape[1], 8)
        or pi.shape != (len(w), m + 1, m + 1)
        or not np.isfinite(pi).all()
        or pi.min() < 0
        or pi[:, 0].any()
        or np.triu(pi, k=1).any()
        or not np.allclose(pi.sum((1, 2)), 1, atol=1e-9, rtol=0)
    ):
        raise ValueError("Invalid joint distribution of total and present evidence")
    e = np.zeros((len(w), m + 1))
    e[:, 0] = 1
    for v in w.T:
        e[:, 1:] += v[:, None] * e[:, :-1]
    normal = e[:, 1:]
    complete = np.diagonal(pi[:, 1:, 1:], axis1=1, axis2=2) / normal
    fractional = (pi[:, 1:, 1:] / np.arange(1, m + 1)[None, :, None]).sum(1) / normal
    return complete, fractional


def positions(x, n, low, high, name, increasing=False):
    a = np.asarray(x)
    if (
        a.ndim != 1
        or not 1 <= len(a) <= n
        or a.dtype.kind not in "iu"
        or a.min() < low
        or a.max() > high
        or (increasing and (np.diff(a.astype(int)) <= 0).any())
    ):
        raise ValueError("Invalid " + name)
    return a.astype("i")


class Forecast:
    """One finite experiment per paragraph, conditionally independent given its status."""

    def __init__(self, odds, negative, positive, counts, cuts=(1, 3, 5, 8)):
        self.w, self.p, self.r, self.pi = [
            np.array(a, dtype=float, copy=True) for a in (odds, negative, positive, counts)
        ]
        self.complete, self.fraction = coefficients(self.w, self.pi)
        self.n, self.size = self.w.shape
        self.cuts = positions(cuts, 32, 1, min(32, self.size), "cuts", True)
        if (
            self.p.ndim != 3
            or self.p.shape[:2] != self.w.shape
            or self.p.shape != self.r.shape
            or not 1 <= self.p.shape[2] <= 128
            or not np.isfinite(self.p).all()
            or not np.isfinite(self.r).all()
            or self.p.min() < 1e-12
            or self.r.min() < 0
            or not all(np.allclose(a.sum(2), 1, atol=1e-9, rtol=0) for a in (self.p, self.r))
        ):
            raise ValueError("Invalid conditional review distributions")
        self.default = np.broadcast_to(np.arange(self.size, dtype="i"), self.w.shape)

    def _value(self, idx, lengths, single):
        result = extension("reread").expected(
            self.w,
            self.p,
            self.r,
            self.complete,
            self.fraction,
            self.cuts,
            idx,
            lengths,
            single,
        )
        if not np.isfinite(result).all() or result.min() < -1e-9 or result.max() > 1 + 1e-8:
            raise ArithmeticError("Probabilities must stay in the unit interval")
        return result

    def gains(self):
        """Expected change if exactly that address were reviewed. Shape [q,n,k,2]."""
        return self._value(self.default, np.array([0], "i"), True)

    def values(self, order, lengths):
        """Exact expected utility of each specified purchase prefix under the forecast."""
        ix = np.asarray(order)
        if (
            ix.shape != self.w.shape
            or ix.dtype.kind not in "iu"
            or not np.array_equal(np.sort(ix, 1), self.default)
        ):
            raise ValueError("Give a permutation of this shortlist")
        cuts = positions(lengths, self.size + 1, 0, self.size, "lengths", True)
        return self._value(ix.astype("i"), cuts, False)

    def posterior(self, observations):
        """Order by updated odds. Unread outcomes are denoted by -1."""
        z = np.asarray(observations)
        if (
            z.shape != self.w.shape
            or z.dtype.kind != "i"
            or z.min() < -1
            or z.max() >= self.p.shape[-1]
        ):
            raise ValueError("One bin index per paid observation and -1 for each unpaid one")
        a, b = np.nonzero(z >= 0)
        ix = a, b, z[a, b]
        weight = self.w.copy()
        weight[a, b] *= self.r[ix] / self.p[ix]
        return weight


@dataclass(frozen=True)
class Schedule:
    choices: np.ndarray
    paid: np.ndarray
    tokens: int
    quota: int
    foregone: int


def schedule(order, levels, price, reward, numerator, denominator=8):
    """Allocate a hard token cap to a block. Rounding each menu charge up to pairs
    of tokens permits 32 reviews of up to 384 tokens in the checked solver. Only
    model inputs count in this function. Do not equate its bill with runtime.
    """
    order, price, reward = map(np.asarray, (order, price, reward))
    if (
        price.ndim != 2
        or not price.size
        or order.shape != price.shape
        or order.dtype.kind not in "iu"
        or price.dtype.kind not in "iu"
        or price.min() < 1
        or price.max() > 384
        or price.shape[1] > 32
        or not (np.sort(order, 1) == np.arange(price.shape[1])).all()
        or not all(isinstance(z, (int, np.integer)) for z in (numerator, denominator))
        or not 0 <= numerator <= denominator
        or denominator <= 0
    ):
        raise ValueError("Invalid prices, permutations or budget")
    n, m = price.shape
    levels = positions(levels, m + 1, 0, m, "menu", True)
    if (
        levels[0] != 0
        or levels[-1] != m
        or not np.isfinite(reward).all()
        or reward.shape != (n, len(levels))
        or np.abs(reward).max() > 15
    ):
        raise ValueError("Need zero and full actions with bounded forecast gains")
    quota = int(price.sum()) * int(numerator) // int(denominator)
    charged = np.take_along_axis(price, order, axis=1).astype(int).cumsum(1)
    cost = np.column_stack([np.zeros(n, int), charged[:, levels[1:] - 1]])
    if numerator == denominator:
        counts = np.full(n, m, dtype=int)
    elif numerator == 0:
        counts = np.zeros(n, dtype=int)
    else:
        utility = np.rint(SCALE * reward).astype(int)
        counts = levels[choose(utility, (cost + 1) // 2, quota // 2).actions]
    paid = np.argsort(order, axis=1) < counts[:, None]
    tokens = int(price[paid].sum())
    if tokens > quota:
        raise ArithmeticError("Budget overrun")
    return Schedule(counts, paid, tokens, quota, quota - tokens)
