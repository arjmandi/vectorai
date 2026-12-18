"""Exact union of immutable query-local event prefixes over replicated queues."""

from dataclasses import dataclass

import numpy as np

from .guava import Bursts, literal
from .guten import check

BILLS = (1472, 1504, 1535, 1775)
MAIN = 1535


def rates(x):
    check(x.ndim == 2 and np.isfinite(x).all() and (x >= 0).all() and x.shape[1] >= 1)
    return np.minimum.accumulate(x.astype("d"), axis=1)


@dataclass(frozen=True)
class Draws:
    cluster: np.ndarray
    weight: np.ndarray
    budget: np.ndarray

    @classmethod
    def make(cls, cluster, weight, budget):
        check(weight.ndim == 2 and min(weight.shape) > 0 and cluster.ndim == budget.ndim == 1)
        check(
            len(cluster) > 0
            and cluster.dtype.kind in "iu"
            and cluster.min() >= 0
            and cluster.max() < weight.shape[1]
        )
        check(
            weight.shape[0] == len(budget)
            and np.isfinite(weight).all()
            and np.isfinite(budget).all()
        )
        check(
            (weight >= 0).all()
            and (budget >= 0).all()
            and budget.max() < 2**62
            and weight.max() < 2**60
        )
        check(
            np.array_equal(weight, weight.astype("i8"))
            and np.array_equal(budget, budget.astype("i8"))
        )
        return cls(cluster.astype("i8"), weight.astype("i8"), budget.astype("i8"))

    def slow(self, z):
        y = rates(z)
        n, width = y.shape
        check(n == len(self.cluster))
        seen = np.zeros((n, width), bool)
        for w, b in zip(self.weight, self.budget, strict=True):
            for i, _c, k in literal(z, (y > 0).sum(1), w[self.cluster], b):
                seen[i, k] = True
        check(np.array_equal(seen, np.arange(width) < seen.sum(1)[:, None]))
        return seen.sum(1)

    def visit(self, z):
        """Depth reached by any copy in any draw, not the total number of copies served."""
        y = rates(z)
        n, width = y.shape
        check(n == len(self.cluster) and int(self.weight.max()) * y.size < 2**62)
        out = np.zeros(n, np.int64)
        tab = Bursts.make(y, (y > 0).sum(1))
        if len(tab.start) == 1:
            return out
        start = tab.start[:-1]
        q = tab.question[start]
        length = np.diff(tab.start)
        h = len(start)
        g = self.cluster[q]
        d, m = self.weight.shape
        total = np.zeros((h + 1, m), np.int64)
        total[np.arange(1, h + 1), g] = length
        np.cumsum(total, axis=0, out=total)
        lo = np.zeros(d, int)
        hi = np.full(d, h + 1, int)

        def charge(k):
            return np.einsum("ij,ij->i", self.weight, total[k])

        while np.any(hi - lo > 1):
            mid = (hi + lo) // 2
            allowed = charge(mid) <= self.budget
            lo = np.where(allowed, mid, lo)
            hi = np.where(allowed, hi, mid)
        spare = self.budget - charge(lo)
        check((spare >= 0).all())
        active = lo < h
        k = lo[active]
        rem = spare[active]
        check((rem < length[k] * self.weight[active, g[k]]).all())
        # lo is a boundary. A completed burst has an index strictly below it.
        cut = np.where(self.weight > 0, lo[:, None], 0).max(0)
        got = np.where(np.arange(h) < cut[g], length, 0)
        np.maximum.at(got, k, np.minimum(length[k], rem))
        use = got > 0
        np.maximum.at(out, q[use], (tab.step[start] + got)[use])
        check((out <= (y > 0).sum(1)).all())
        return out

    def needed(self, previous, depth, ceiling):
        return np.flatnonzero(self.visit(bounds(previous, depth, ceiling)) > depth)


def bounds(previous, depth, ceiling):
    """Previous bids by step followed by the exact next priority and possible later keys."""
    n, m = previous.shape
    check(n > 0 and depth.shape == (n,) and depth.dtype.kind in "iu")
    check(depth.min() >= 0 and depth.max() <= m and ceiling.shape == previous.shape)
    t = np.arange(m)[None, :]
    check(
        np.array_equal(previous > 0, t < depth[:, None])
        and np.isfinite(previous).all()
        and (previous >= 0).all()
    )
    check(
        (ceiling >= 0).all()
        and np.isfinite(ceiling).all()
        and (np.diff(ceiling, axis=1) <= 0).all()
    )
    check((ceiling[t + depth[:, None] >= m] == 0).all())
    pick = np.maximum(0, t - depth[:, None].astype(int))
    u = np.take_along_axis(ceiling, pick, axis=1)
    return rates(np.where(t < depth[:, None], previous, u))


def loose(offers, depth, width):
    """The exposed raw bid is always safe for this and all later running minima."""
    check(offers.shape == depth.shape and (offers >= 0).all() and np.isfinite(offers).all())
    check((offers[depth == width] == 0).all())
    return offers[:, None] * (np.arange(width) + depth[:, None] < width)


def simulate(draws, bids, depth, kind="loose"):
    """Loose uses only known bids. Exact is a lower bound on rounds given future keys."""
    z = rates(bids)
    n, m = z.shape
    check(kind in ("loose", "exact"))
    goal = draws.visit(z)
    check((depth <= goal).all())
    paid = depth.copy()
    sizes = []
    while True:
        t = np.arange(m)
        history = np.where(t < paid[:, None], bids, 0.0)
        j = np.c_[z, np.zeros(n)]
        first = j[np.arange(n), paid]
        cap = loose(first, paid, m)
        if kind == "exact":
            cap = np.take_along_axis(j, np.minimum(m, t + paid[:, None]), axis=1)
        take = draws.needed(history, paid, cap)
        if not len(take):
            break
        check((paid[take] < goal[take]).all())
        paid[take] += 1
        sizes.append(len(take))
    check(np.array_equal(goal, paid) and sum(sizes) == (goal - depth).sum())
    return goal, sizes


def verify(draws, bids, depth):
    from .native import extension

    tab = Bursts.make(bids, depth)
    out = extension("pecan").compare(
        bids, draws.cluster, draws.weight, draws.budget, tab.question, tab.step, tab.start
    )
    return out[: len(bids)], out[len(bids) :]
