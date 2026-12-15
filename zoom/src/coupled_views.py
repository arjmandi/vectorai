"""Resolve contradictions between individually optimal displays.

Branch on a span which would disappear at the next level. Each node represents
an interval of permitted release dates for every span. The open queue supplies
an additive certificate even if the answer is requested immediately.
"""

from dataclasses import dataclass
from heapq import heappop, heappush
from operator import index

import numpy as np

from .claim_mask import Requirements, integers
from .native import extension


@dataclass
class Reply:
    popped: int
    calls: int
    reused: int
    remaining: int
    low: float
    high: float
    views: np.ndarray

    @property
    def regret(self):
        return max(0.0, self.high - self.low)


@dataclass
class Node:
    left: np.ndarray
    right: np.ndarray
    value: np.ndarray
    views: np.ndarray


class Planner:
    def __init__(self, law, caps, engine="auto"):
        self.law = law
        self.fees = law.cost
        self.caps = integers(caps, 0, 1000000)
        if np.any(np.diff(self.caps) < 0):
            raise ValueError("Growing word budgets required")
        self.count = len(caps)
        self.n = law.n
        self.prior = law.marginal()
        self.log_blank = float(np.log1p(-law.p).sum())
        self.positive = -np.expm1(self.log_blank)
        self.calls = 0
        self.reused = 0
        self.rewards = -np.log1p(-law.p)
        if engine == "auto":
            w = np.r_[0, np.cumsum(self.fees)]
            width = np.arange(self.n) - np.searchsorted(w, w[1:] - self.caps[-1]) + 1
            engine = "gap" if width.mean() < 48 else "envelope"
            if np.array_equal(law.p, law.q):
                engine = "add"
        if engine == "add" and not np.array_equal(law.p, law.q):
            raise ValueError("An additive reduction requires independent positions")
        if engine not in ("gap", "envelope", "add"):
            raise ValueError("Unknown algorithm")
        self.engine = engine
        self.solve = extension(
            {"gap": "claim_gap", "envelope": "claim_mask", "add": "claim_add"}[engine]
        ).run
        self.best = -np.inf
        self.keep = None
        self.queue = []
        self.popped = 0
        self.pushed = 0

    def scores(self, locks, caps):
        self.calls += 1
        if self.engine == "add":
            amount, views = self.solve(self.rewards, self.fees, locks, caps)
            log_mass = self.log_blank + amount
        elif self.engine == "gap":
            log_mass, views, *_ = self.solve(self.law.p, self.law.q, self.fees, locks, caps)
        else:
            log_mass, views, *_ = self.solve(self.law.p, self.law.q, self.fees, locks, caps, True)
        if self.positive <= 0:
            return np.zeros(len(caps)), views
        # (F(A)-F(empty))/(1-F(empty)), using stable differences.
        z = np.clip(log_mass, self.log_blank, 0.0)
        gain = np.exp(z) * (-np.expm1(self.log_blank - z)) / self.positive
        return gain, views

    def conflict(self, plan):
        bad = plan[:-1] & ~plan[1:]
        if not bad.any():
            return None
        r, i = np.nonzero(bad)
        t = np.argmax(self.prior[i] * np.sqrt(self.fees[i]))
        return int(r[t]), int(i[t])

    def record(self, value, views):
        if value > self.best:
            self.best = value
            self.keep = views.copy()

    def submit(self, node):
        value = float(node.value.mean())
        if value <= self.best:
            return
        split = self.conflict(node.views)
        if split is None:
            self.record(value, node.views)
            return
        self.pushed += 1
        heappush(self.queue, (-value, self.pushed, split, node))

    def initial(self):
        blank = np.zeros(self.n, np.int32)
        y, h = self.scores(blank, self.caps)
        for anchor in range(self.count - 1, -1, -1):
            values, views = y.copy(), h.copy()
            for k in range(anchor - 1, -1, -1):
                if (views[k] & ~views[k + 1]).any():
                    locks = np.where(views[k + 1], 0, -1).astype(np.int32)
                    w, t = self.scores(locks, self.caps[k : k + 1])
                    values[k], views[k] = w[0], t[0]
                else:
                    self.reused += 1
            for k in range(anchor + 1, self.count):
                if (views[k - 1] & ~views[k]).any():
                    locks = views[k - 1].astype(np.int32)
                    w, t = self.scores(locks, self.caps[k : k + 1])
                    values[k], views[k] = w[0], t[0]
                else:
                    self.reused += 1
            self.record(float(values.mean()), views)
        self.submit(Node(blank, blank + self.count, y, h))

    def branch(self, node, k, j, early):
        left, right = node.left.copy(), node.right.copy()
        if early:
            right[j] = k
        else:
            left[j] = k + 1
        values, views = node.value.copy(), node.views.copy()
        # A forced early appearance can invalidate many larger views. First
        # inspect the adjacent one. The untouched levels retain valid upper bounds.
        visit = range(k + 1, self.count) if early else range(k, -1, -1)
        for i in visit:
            if views[i, j] == early:
                self.reused += 1
                continue
            fixed = right <= i
            if self.fees[fixed].sum() > self.caps[i]:
                return
            locks = fixed.astype(np.int32) - (left > i).astype(np.int32)
            w, t = self.scores(locks, self.caps[i : i + 1])
            values[i], views[i] = w[0], t[0]
            if values.mean() <= self.best:
                return
        self.submit(Node(left, right, values, views))

    def high(self):
        return max(self.best, -self.queue[0][0]) if self.queue else self.best

    def trace(self, limit=128, precision=0.001, record=()):
        budget = index(limit)
        if budget < 0 or precision < 0 or not np.isfinite(precision):
            raise ValueError("Nonnegative stopping criteria required")
        if self.keep is not None:
            raise ValueError("Create a new planner for a fresh trace")
        self.initial()
        checkpoints = {index(t) for t in record}
        while True:
            high = self.high()
            done = high <= self.best + precision or self.popped >= budget
            if self.popped in checkpoints or done:
                yield Reply(
                    self.popped,
                    self.calls,
                    self.reused,
                    len(self.queue),
                    self.best,
                    high,
                    self.keep.copy(),
                )
            if done:
                break
            _, _, (k, j), node = heappop(self.queue)
            self.popped += 1
            self.branch(node, k, j, False)
            self.branch(node, k, j, True)


def plan(p, q, cost, caps, **kwargs):
    return list(Planner(Requirements(p, q, cost), caps).trace(**kwargs))[-1]
