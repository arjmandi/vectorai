"""Exact allocation on replicated queues with a common public price for each call."""

from dataclasses import dataclass
from heapq import heapify, heappop, heappush

import numpy as np

from .guten import check


def literal(bids, depth, copies, budget):
    """Slow reference. Each copy can expose at most its next priority."""
    q = [
        (-float(bids[i, 0]), i, c, 0) for i in np.flatnonzero(depth) for c in range(int(copies[i]))
    ]
    heapify(q)
    out = []
    for _ in range(budget):
        if not q:
            break
        _, i, c, k = heappop(q)
        out.append((i, c, k))
        k += 1
        if k < depth[i]:
            heappush(q, (-float(bids[i, k]), i, c, k))
    return out


@dataclass
class Bursts:
    # Each entry in start gives the offset of one burst in the event stream.
    # start also includes the exclusive end of the last burst.
    start: np.ndarray
    question: np.ndarray
    step: np.ndarray

    @classmethod
    def make(cls, bids, depth):
        n, width = bids.shape
        check(depth.shape == (n,) and depth.dtype.kind in "iu")
        check(((depth >= 0) & (depth <= width)).all())
        i, k = np.nonzero(np.arange(width) < depth[:, None])
        if not len(i):
            return cls(np.zeros(1, int), i, k)
        key = np.minimum.accumulate(bids.astype("d"), axis=1)[i, k]
        check(np.isfinite(key).all())
        order = np.lexsort((k, i, -key))
        i, k, key = i[order], k[order], key[order]
        cuts = np.flatnonzero((i[1:] != i[:-1]) | (key[1:] != key[:-1])) + 1
        return cls(np.r_[0, cuts, len(i)], i, k)

    def expanded(self, copies, budget):
        out = []
        for a, b in zip(self.start[:-1], self.start[1:], strict=True):
            i = self.question[a]
            for c in range(int(copies[i])):
                for k in self.step[a:b]:
                    if len(out) == budget:
                        return out
                    out.append((i, c, k))
        return out

    def tally(self, n, budget):
        # Original, unreplicated queue.
        return np.bincount(self.question[:budget], minlength=n)

    def apply(self, cluster, weights, budgets, values):
        """For each draw, sum the outcomes at that draw's realized per-copy depths.

        values[i,k] is the vector of metrics after paying for k calls to i.
        weights[b,g] counts complete copies of article g in bootstrap draw b.
        No summand is an input to the order of service.
        """
        nd, groups = weights.shape
        n, stages, m = values.shape
        check(cluster.shape == (n,) and cluster.min() >= 0 and cluster.max() < groups)
        check(budgets.shape == (nd,) and budgets.dtype.kind in "iu" and (budgets >= 0).all())
        check((weights >= 0).all() and (weights == np.floor(weights)).all())
        check(values.dtype.kind == "f")
        base = np.zeros((groups, m), "d")
        np.add.at(base, cluster, values[:, 0])
        total = weights @ base
        if len(self.start) == 1:
            return total, np.zeros(nd, int)

        i, k = self.question, self.step
        check(i.max() < n and k.max() < stages - 1)
        start = self.start
        owner = cluster[i[start[:-1]]]
        length = np.diff(start)
        count = np.zeros((len(start), groups), "d")
        count[np.arange(1, len(start)), owner] = length
        np.cumsum(count, axis=0, out=count)
        possible = weights @ count[-1]
        budget = np.minimum(budgets, possible).astype("i8")
        check(possible.max() < 2**52)

        def charge(pos):
            return np.einsum("ij,ij->i", weights, count[pos]).astype("i8")

        # Last affordable boundary, including every consecutive zero-copy burst.
        lo = np.zeros(nd, int)
        hi = np.full(nd, len(start), int)
        for _ in range((len(start) - 1).bit_length()):
            mid = (lo + hi) // 2
            mask = charge(mid) <= budget
            lo, hi = np.where(mask, mid, lo), np.where(mask, hi, mid)
        check((hi == lo + 1).all())
        left = budget - charge(lo)
        inside = lo < len(length)
        check((left >= 0).all() and (left[~inside] == 0).all())
        p = lo[inside]
        check((left[inside] < length[p] * weights[inside, owner[p]]).all())

        # Prefix of increments per article, then full and partial copies of the
        # first unaffordable burst. A within-burst prefix belongs to one copy.
        step = values[i, k + 1] - values[i, k]
        cs = np.vstack([np.zeros((1, m)), np.cumsum(step, axis=0, dtype="d")])
        delta = np.diff(cs[start], axis=0)
        prefix = np.zeros((len(start), groups, m), "d")
        prefix[np.arange(1, len(start)), owner] = delta
        np.cumsum(prefix, axis=0, out=prefix)
        for a in range(0, nd, 768):
            b = slice(a, a + 768)
            total[b] += np.einsum("ij,ijm->im", weights[b], prefix[lo[b]])
        whole, part = np.divmod(left[inside], length[p])
        total[inside] += whole[:, None] * delta[p] + cs[start[p] + part] - cs[start[p]]
        return total, budget


def consecutive(order, depth):
    n = len(order)
    check(np.array_equal(np.sort(order), np.arange(n)))
    rank = np.empty(n, int)
    rank[order] = n - np.arange(n)
    return np.broadcast_to(rank[:, None], (n, int(depth.max())))


def verify(bids, depth, table, cluster, weights, budgets, values, computed, draws):
    for r in draws:
        copies = weights[r, cluster].astype(int)
        path = literal(bids, depth, copies, budgets[r])
        check(path == table.expanded(copies, budgets[r]))
        i = np.repeat(np.arange(len(copies)), copies)
        offset = np.cumsum(copies) - copies
        calls = np.zeros(len(i), int)
        for j, c, k in path:
            check(k == calls[offset[j] + c])
            calls[offset[j] + c] += 1
        check(np.allclose(values[i, calls].sum(0), computed[r], rtol=0, atol=1e-8))
