"""Verify scored rankings for a continuum of user preferences using hard intervals."""

from dataclasses import dataclass
from fractions import Fraction
from operator import index

import numpy as np

from .native import extension

SCALE = 1 << 18
LIMIT = (1 << 31) - 1


def quantize(value):
    """Use one grid for both log relevance and log length."""
    y = np.rint(np.asarray(value, dtype=np.float64) * SCALE)
    if not np.all(np.abs(y) <= LIMIT):
        raise ValueError("Nonfinite or out-of-range fixed-point value")
    return y.astype(np.int64)


def vector(x, n=None, nonnegative=False):
    a = np.asarray(x)
    if (
        a.ndim != 1
        or not a.size
        or (n is not None and a.size != n)
        or a.dtype.kind not in "iu"
        or np.any(a > LIMIT)
        or np.any(a < (0 if nonnegative else -LIMIT))
    ):
        raise ValueError("Expected a bounded integer vector")
    return np.ascontiguousarray(a, dtype=np.int64)


def size(q, n, least=1):
    if isinstance(q, (bool, np.bool_)):
        raise ValueError("Invalid size")
    k = index(q)
    if k < least or k > n:
        raise ValueError("Invalid size")
    return k


def ordered(a, c, k, p=0):
    """Lexicographic ranking. Use exact integer comparisons at arbitrary rational p."""
    a = vector(a)
    k = size(k, len(a))
    c = vector(c, len(a), True)
    p = Fraction(p)
    if not 0 <= p <= 1:
        raise ValueError("Preference out of range")
    if p.denominator <= LIMIT:
        return np.argsort(c * p.numerator - a * p.denominator, kind="stable")[:k]
    return np.asarray(
        sorted(range(len(a)), key=lambda i: int(c[i]) * p.numerator - int(a[i]) * p.denominator)[:k]
    )


def winners(a, c, k, grid=0):
    """All winners, ascending source ID. A positive grid includes grid+1 uniform prices."""
    a = vector(a)
    c = vector(c, len(a), True)
    return extension("price_path").winners(a, c, size(k, len(a)), size(grid, LIMIT, 0))[0]


@dataclass(frozen=True)
class Path:
    ids: np.ndarray
    scores: np.ndarray
    costs: np.ndarray
    k: int
    grid: int

    def open(self, price=0, k=None):
        p = Fraction(price)
        if self.grid and (self.grid * p).denominator != 1:
            raise ValueError("A sampled plan cannot answer intermediate prices")
        given = self.k if k is None else size(k, self.k)
        chosen = ordered(self.scores, self.costs, given, p)
        return self.ids[chosen].copy(), self.scores[chosen].copy()


class Inspector:
    """Ask for exactly the still-unknown winners at their optimistic intercepts."""

    def __init__(self, low, high, cost, k, grid=0):
        self.low = vector(low).copy()
        n = self.low.size
        self.high = vector(high, n).copy()
        if np.any(self.low > self.high):
            raise ValueError("Invalid bounds")
        self.cost = vector(cost, n, True).copy()
        self.k = size(k, n)
        self.grid = size(grid, LIMIT, 0)
        self.unknown = self.low != self.high
        self.trace = []
        self.pending = None
        self.path = None

    def request(self):
        if self.pending is None:
            ids, possible, sky, events = extension("price_path").winners(
                self.high, self.cost, self.k, self.grid
            )
            self.pending = ids[self.unknown[ids]]
            self.trace.append((len(self.pending), possible, sky, events))
            if not self.pending.size:
                self.path = Path(ids, self.high[ids], self.cost[ids], self.k, self.grid)
        return self.pending.copy()

    def supply(self, values):
        if self.pending is None or not self.pending.size:
            raise ValueError("No outstanding request")
        batch = self.pending
        x = vector(values, len(batch))
        if np.any(x < self.low[batch]) or np.any(x > self.high[batch]):
            raise ValueError("Response violated the promised interval")
        self.high[batch] = x
        self.unknown[batch] = False
        self.pending = None

    def finish(self, reveal):
        while len(batch := self.request()):
            self.supply(reveal(batch))
        return self.path


def theorem_set(low, high, truth, cost, k, grid=0):
    """Independent, quadratic characterization. For the proof audit on small fixtures."""
    low = vector(low)
    high = vector(high, len(low))
    truth = vector(truth, len(low))
    if np.any(low > truth) or np.any(truth > high):
        raise ValueError("Invalid instance")
    out = []
    for i in np.flatnonzero(high != low):
        temp = truth.copy()
        temp[i] = high[i]
        if i in winners(temp, cost, k, grid):
            out.append(i)
    return np.asarray(out, dtype=np.int64)
