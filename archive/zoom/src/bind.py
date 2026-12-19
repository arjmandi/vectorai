"""Price complete phrases with an integer charge for opening each quotation."""

from dataclasses import dataclass
from fractions import Fraction
from operator import index

import numpy as np

from .native import extension

LIMIT = 1 << 60


def check(ok):
    if not ok:
        raise ValueError("Check spans, nonnegative weights, opening charge and source boundaries")


def integer(v):
    x = np.asarray(v)
    check(x.dtype.kind in "iu" or not x.size)
    if x.size:
        check(0 <= int(x.min()) and int(x.max()) <= LIMIT)
    return np.ascontiguousarray(x, dtype="i8")


def merged(pieces):
    """Integer coordinates are half open. Join touching runs."""
    result = []
    for a, b in sorted(pieces):
        if result and result[-1][1] >= a:
            result[-1] = (result[-1][0], max(result[-1][1], b))
        elif a < b:
            result.append((a, b))
    return result


@dataclass(frozen=True)
class Line:
    ends: np.ndarray
    opened: np.ndarray
    fee: int

    @classmethod
    def make(cls, ends, fee):
        v = integer(ends)
        h = index(fee)
        check(
            0 <= h <= LIMIT and v.ndim == 1 and len(v) > 0 and v[0] > 0 and (np.diff(v) > 0).all()
        )
        check(int(v[-1]) + (len(v) - 1) * (h + 1) + h <= LIMIT)
        return cls(v, v + np.arange(len(v)) * (h + 1) + h, h)

    def lift(self, coords):
        v = integer(coords)
        if v.shape == (0,):
            v = v.reshape(0, 2)
        check(
            v.ndim == 2
            and v.shape[1] == 2
            and (v[:, 1] > v[:, 0]).all()
            and (v[:, 1] <= self.ends[-1]).all()
        )
        k = self.ends.searchsorted(v[:, 0], side="right")
        check((v[:, 1] <= self.ends[k]).all())
        out = v + k[:, None] * (self.fee + 1)
        out[:, 1] += self.fee
        return out

    def read(self, occupied):
        runs = merged(occupied)
        if not runs:
            return []
        x = np.array(runs, dtype="i8")
        j = self.opened.searchsorted(x[:, 0], side="right")
        check((j < len(self.ends)).all() and (x[:, 1] <= self.opened[j]).all())
        x -= j[:, None] * (self.fee + 1)
        x[:, 1] -= self.fee
        floor = np.r_[0, self.ends[:-1]]
        check((x[:, 0] >= floor[j]).all())
        return [(a, b) for a, b in x.tolist() if a < b]

    def price(self, intervals):
        return sum(b - a + self.fee for a, b in intervals)


@dataclass(frozen=True)
class Statistics:
    calls: int
    depth: int
    terminal: int
    splits: int
    cells: int
    events: int
    visits: int
    erased: int
    tests: int
    limit: int


@dataclass(frozen=True)
class Field:
    line: Line
    prices: np.ndarray
    stats: Statistics

    def threshold(self, rate, strict=False):
        """At price zero include unmentioned words on the weak branch."""
        r = Fraction(rate)
        check(r >= 0)
        if not strict and not r:
            return [
                (a, b)
                for a, b in zip(
                    [0, *self.line.ends[:-1].tolist()], self.line.ends.tolist(), strict=True
                )
            ]
        return self.line.read(
            (a, b)
            for a, b, u, v in self.prices.tolist()
            if u * r.denominator >= v * r.numerator + int(strict)
        )

    def reveal(self, budget):
        """A stable partial prefix, plus a rigorous upper bound at this hard cap."""
        cap = index(budget)
        check(cap >= 0)
        s = []
        total = Fraction(0)
        for a, b, p, q in self.prices.tolist():
            use = min(cap, b - a)
            if not use:
                break
            total += Fraction(p * use, q)
            s.append((a, a + use))
            cap -= use
        rows = self.line.read(s)
        check(self.line.price(rows) <= budget)
        return rows, total


def build(line, spans, weights, quadratic=False):
    a = line.lift(spans)
    p = integer(weights)
    check(p.shape == (len(a),))
    records, *stats = extension("bind").build(a, p, quadratic)
    return Field(line, records, Statistics(*stats))


def earned(intervals, spans, weights):
    """Credit intervals covered by individual quotations. No matches across a jump."""
    if not len(intervals):
        return 0
    z = np.asarray(intervals, dtype="i8")
    a = np.asarray(spans, dtype="i8").reshape(-1, 2)
    j = z[:, 0].searchsorted(a[:, 0], side="right") - 1
    mask = (j >= 0) & (a[:, 1] <= z[j, 1])
    return int(np.asarray(weights, dtype="i8")[mask].sum())


def verify(field, spans, weights):
    """Allocate every phrase to its lowest-price cells with exact conservation."""
    return extension("bind_audit").verify(field.prices, field.line.lift(spans), integer(weights))
