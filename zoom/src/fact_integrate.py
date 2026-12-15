"""Interpret a question as a decision on one or two independently estimated phrase measures."""

import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from itertools import accumulate

import numpy as np

from .fact_spans import LOG, evaluate
from .native import extension

EPS = 1e-10


def comparison(a, b, rule):
    """Known positive mass. Every omitted pair is excluded. Ties in dates favor the first item."""
    if rule == "same":
        return math.fsum(x * b.get(key, 0.0) for key, x in a.items())
    if rule not in ("earlier", "later"):
        raise ValueError(rule)
    labels = sorted(b)
    mass = [0.0, *accumulate(b[k] for k in labels)]
    if rule == "earlier":
        return math.fsum(v * (mass[-1] - mass[bisect_left(labels, k)]) for k, v in a.items())
    return math.fsum(v * mass[bisect_right(labels, k)] for k, v in a.items())


def bracket(a, b, rule, tight=True):
    """The exact envelope for equality with arbitrary remaining labels in an open vocabulary."""
    lo = comparison(a, b, rule)
    x = max(0.0, 1.0 - math.fsum(a.values()))
    y = max(0.0, 1.0 - math.fsum(b.values()))
    hi = lo + x + y - x * y
    if rule == "same" and tight:
        separate = x * max(b.values(), default=0.0) + y * max(a.values(), default=0.0)
        shared = x * y + max(
            (x * b.get(k, 0.0) + y * a.get(k, 0.0) for k in a.keys() | b.keys()), default=0.0
        )
        hi = lo + max(separate, shared)
    return lo, hi


class Ranked:
    def __init__(self, source, lines, scores, width, temperature, whole=False):
        self.source = source
        self.lines = lines
        self.order = extension("fact_order").Phrases(scores, source.line, width, temperature)
        mass = evaluate(scores, source.line, len(lines), width, temperature)[:, LOG]
        self.logz = float(np.logaddexp.reduce(mass))
        self.n = len(self.order)
        self.whole = whole
        if not self.n:
            raise ValueError("No visible words in article")

    def get(self, k):
        for logit, i, j in self.order.take(min(k, len(self.order))):
            slot = self.source.extract(self.lines, int(i), int(j))
            yield slot, math.exp(logit - self.logz)


class Fixed:
    """A point measure. For example, an unambiguous training quotation."""

    def __init__(self, slot):
        self.slot = slot
        self.n = 1
        self.whole = True

    def get(self, k):
        if k:
            yield self.slot, 1.0


@dataclass
class Measure:
    underlying: object
    transform: object
    weights: dict = field(default_factory=dict)
    examples: dict = field(default_factory=dict)
    read: int = 0

    @property
    def pending(self):
        return self.underlying.n - self.read

    def step(self, full=False):
        k = self.pending if full or self.underlying.whole else min(self.pending, max(1, self.read))
        if not k:
            raise ArithmeticError("Measure exhausted")
        old = self.read
        for slot, prob in self.underlying.get(k):
            key = self.transform(slot[3])
            self.weights[key] = self.weights.get(key, 0.0) + prob
            self.examples.setdefault(key, slot)
            self.read += 1
        if self.read != old + k:
            raise ArithmeticError("Invalid request")
        if not self.pending and not math.isclose(
            math.fsum(self.weights.values()), 1.0, rel_tol=EPS
        ):
            raise ArithmeticError("Inconsistent phrase mass")

    def top(self):
        return max(self.weights, key=self.weights.get)

    def remaining(self):
        return max(0.0, 1 - math.fsum(self.weights.values())) if self.pending else 0.0


@dataclass(frozen=True)
class Decision:
    answer: object
    lo: float
    hi: float
    visited: int
    total: int
    rounds: int
    exposed: float


def word(m, full=False):
    """Recover the MAP label, returning its highest-scoring source span as the citation."""
    rounds = 0
    while True:
        m.step(full)
        rounds += 1
        best = m.top()
        first = m.weights[best]
        other = max((v for k, v in m.weights.items() if k != best), default=0.0)
        r = m.remaining()
        if not m.pending or first > other + r + EPS:
            return Decision(best, first, first + r, m.read, m.underlying.n, rounds, 1 - r)


def pair(left, right, rule, full=False, tight=True, parallel=False):
    left.step(full)
    right.step(full)
    rounds = 1
    while True:
        lo, hi = bracket(left.weights, right.weights, rule, tight)
        if lo > 0.5 + EPS or hi < 0.5 - EPS or not (left.pending or right.pending):
            return Decision(
                lo > 0.5,
                lo,
                hi,
                left.read + right.read,
                left.underlying.n + right.underlying.n,
                rounds,
                (1 - left.remaining()) * (1 - right.remaining()),
            )
        if parallel:
            for item in (left, right):
                if item.pending:
                    item.step()
        else:
            max((m for m in (left, right) if m.pending), key=lambda q: q.remaining()).step()
        rounds += 1
