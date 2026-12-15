"""Whole source excerpts with a surcharge per jump to another part of the book.

The price solution includes one opening charge on *each* nonempty display.
At a hard limit we allow the first opening for free. Reporting code adds it
back to the cost limit when forming the certificate.
"""

from dataclasses import dataclass
from operator import index

import numpy as np

from .native import extension
from .scroll import money


def engine():
    return extension("gallery")


def prices(pairs):
    a = money(pairs)
    if a.ndim != 2 or a.shape[1] != 2 or np.any(a[:, 0] < 0) or np.any(a[:, 1] <= 0):
        raise ValueError("Expected pairs of nonnegative numerator and positive denominator")
    return a


def charge(bounds, mask, h, first=False):
    """Sum actual words, number of runs, and cost including the chosen jump price."""
    b = money(bounds)
    x = np.asarray(mask, dtype=bool)
    h = index(h)
    if b.ndim != 1 or len(b) < 2 or b[0] != 0 or np.any(b[1:] <= b[:-1]):
        raise ValueError("Expected ascending word boundaries")
    if x.ndim < 1 or x.shape[-1] != len(b) - 1 or h < 0 or int(b[-1]) + len(b) * h > 2**62:
        raise ValueError("Check price and mask dimensions")
    words = x @ np.diff(b)
    runs = x[..., 0].astype(np.int64) + (x[..., 1:] & ~x[..., :-1]).sum(axis=-1)
    return words, runs, words + h * np.maximum(0, runs - (not first))


@dataclass
class Chain:
    gain: np.ndarray
    cost: np.ndarray
    rebate: np.ndarray

    @classmethod
    def load(cls, gain, cost, rebate):
        return cls(*[money(s) for s in (gain, cost, rebate)])

    @property
    def data(self):
        return self.gain, self.cost, self.rebate

    def solve(self):
        out = engine().path(*self.data)
        r = out.pop("release")
        return Solution(self, r, out)

    def point(self, x):
        return engine().point(*self.data, prices(x)).view(bool)

    def bill(self, mask):
        x = np.asarray(mask, dtype=bool)
        gain = x @ self.gain
        cost = x @ self.cost - (x[..., 1:] & x[..., :-1]) @ self.rebate[1:]
        return gain, cost


@dataclass
class Solution:
    chain: Chain
    release: np.ndarray
    work: dict

    def view(self, x):
        return engine().view(self.release, prices(x)).view(bool)

    def sequence(self):
        return engine().sequence(self.release)

    def frontier(self):
        """One right-continuous choice at every price change. Sorting is separate."""
        order, group = self.sequence()
        n = len(order)
        value = self.chain.gain[order]
        cost = self.chain.cost[order].copy()
        if n:
            place = np.empty(n, dtype=np.int32)
            place[order] = np.arange(n, dtype=np.int32)
            # The later endpoint takes the full discount, even for simultaneous events.
            j = np.maximum(place[:-1], place[1:])
            np.add.at(cost, j, -self.chain.rebate[1:])
        take = np.r_[0, np.flatnonzero(np.diff(group)) + 1, n] if n else np.array([0])
        val = np.r_[0, value.cumsum()][take]
        fees = np.r_[0, cost.cumsum()][take]
        if np.any(np.diff(fees) <= 0):
            raise ArithmeticError("Non-increasing total cost")
        return Frontier(order, group, take, val, fees)


@dataclass
class Frontier:
    order: np.ndarray
    group: np.ndarray
    count: np.ndarray
    value: np.ndarray
    cost: np.ndarray

    def cap(self, budget):
        """Return a real feasible prefix and the linear interpolation bound."""
        budget = money(budget)
        if budget.ndim != 1 or np.any(budget < 0):
            raise ValueError("Expected a sequence of nonnegative budgets")
        j = np.searchsorted(self.cost, budget, side="right") - 1
        mask = self.group < j[:, None]
        selected = np.empty_like(mask)
        selected[:, self.order] = mask
        upper = np.interp(budget, self.cost, self.value)
        return selected, self.value[j], upper


@dataclass
class Gallery:
    boundaries: np.ndarray
    positions: np.ndarray
    mass: np.ndarray

    @classmethod
    def prepare(cls, bounds, positions, gain):
        b, x, w = money(bounds), money(positions), money(gain)
        if b.ndim != 1 or len(b) < 2 or b[0] != 0 or np.any(b[1:] <= b[:-1]):
            raise ValueError("Check paragraph boundaries")
        if x.ndim != 1 or x.shape != w.shape or np.any(x < 0) or np.any(x >= len(b) - 1):
            raise ValueError("Check addresses")
        if np.any(w < 0) or len(np.unique(x)) != len(x):
            raise ValueError("Nonnegative weights and unique locations required")
        p = np.argsort(x)
        p = p[w[p] > 0]
        return cls(b, x[p], w[p])

    def chain(self, fee):
        fee = index(fee)
        if fee < 0 or fee * len(self.boundaries) + int(self.boundaries[-1]) > 2**60:
            raise ValueError("Check first opening price")
        a = self.boundaries[self.positions]
        b = self.boundaries[self.positions + 1]
        rebate = np.zeros(len(a), dtype=np.int64)
        rebate[1:] = np.maximum(fee - (a[1:] - b[:-1]), 0)
        return Chain(self.mass, b - a + fee, rebate)

    def expand(self, kept, fee):
        """Recover the largest maximizing set of full paragraphs, including free bridges."""
        chosen = np.asarray(kept, dtype=bool)
        fee = index(fee)
        if chosen.ndim < 1 or chosen.shape[-1] != len(self.mass) or fee < 0:
            raise ValueError("Check chosen shape and fee")
        n = len(self.boundaries) - 1
        result = np.zeros((*chosen.shape[:-1], n), dtype=bool)
        result[..., self.positions] = chosen
        if not len(self.mass):
            return result
        b = self.boundaries
        source = self.positions
        close = (b[source[1:]] - b[source[:-1] + 1]) <= fee
        for items, target in zip(
            chosen.reshape(-1, len(source)), result.reshape(-1, n), strict=True
        ):
            for j in np.flatnonzero(items[1:] & items[:-1] & close):
                target[source[j] + 1 : source[j + 1]] = True
        return result
