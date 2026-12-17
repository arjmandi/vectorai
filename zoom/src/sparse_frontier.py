"""Exact integer hull comparisons for a large fixed-reader panel."""

from dataclasses import dataclass

import numpy as np

from .guten import check


def vertices(bill, credit):
    """Both arrays are integer counts. Ignore dominated points, including weak ties."""
    p = sorted(range(len(bill)), key=lambda i: (bill[i], -credit[i], i))
    h = []
    for i in p:
        x, y = bill[i], credit[i]
        if h and (bill[h[-1]] == x or credit[h[-1]] >= y):
            continue
        while len(h) > 1:
            a, b = h[-2:]
            # The next segment must have strictly smaller slope.
            if (credit[b] - credit[a]) * (x - bill[b]) > (y - credit[b]) * (bill[b] - bill[a]):
                break
            h.pop()
        h.append(i)
    return h


@dataclass
class Segment:
    value: np.ndarray
    first: np.ndarray
    second: np.ndarray
    share: np.ndarray

    def endpoint(self, names, x, y, j=0):
        if not np.isfinite(self.value[j]):
            return dict(first=None, second=None, share=None, tokens=None, hits=None)
        a, b, v = int(self.first[j]), int(self.second[j]), float(self.share[j])
        return dict(
            first=names[a],
            second=names[b],
            share=v,
            tokens=x[j, a] + v * (x[j, b] - x[j, a]),
            hits=y[j, a] + v * (y[j, b] - y[j, a]),
        )


class Hull:
    """Upper concave envelope of hit counts attainable by a fixed random mixture."""

    def __init__(self, cost, hits):
        x, y = np.asarray(cost), np.asarray(hits)
        check(x.shape == y.shape and x.ndim == 2 and min(x.shape) > 0)
        check(np.isfinite(x).all() and np.isfinite(y).all() and x.min() >= 0 and y.min() >= 0)
        check(
            max(x.max(), y.max()) <= 2**52
            and (x == x.astype("i8")).all()
            and (y == y.astype("i8")).all()
        )
        # Python integers preserve exact slope comparisons even for long workloads.
        lists = [
            vertices(a.astype("i8").tolist(), b.astype("i8").tolist())
            for a, b in zip(x, y, strict=True)
        ]
        self.count = np.array(list(map(len, lists)))
        self.lookup = np.full((len(lists), int(self.count.max())), -1, "i4")
        for i, v in enumerate(lists):
            self.lookup[i, : len(v)] = v
        self.x = x.astype("d", copy=False)
        self.y = y.astype("d", copy=False)
        self.cost = np.where(self.lookup >= 0, np.take_along_axis(self.x, self.lookup, 1), np.inf)
        self.hits = np.where(self.lookup >= 0, np.take_along_axis(self.y, self.lookup, 1), np.inf)

    def cut(self, points, limit, reverse):
        n = len(points)
        w = np.asarray(limit, "d")
        check(w.shape == (n,) and np.isfinite(w).all())
        rows = np.arange(n)
        pos = (points < w[:, None]).sum(1)
        high = np.minimum(pos, self.count - 1)
        low = np.maximum(pos - 1, 0)
        low = np.where(points[rows, high] == w, high, low)
        v = points[rows, low]
        delta = points[rows, high] - v
        p = np.divide(w - v, delta, out=np.zeros(n), where=delta > 0)
        check((p >= 0).all() and (p <= 1).all())
        i = self.lookup[rows, low]
        j = self.lookup[rows, high]
        check((i >= 0).all() and (j >= 0).all())
        field = self.x if reverse else self.y
        legal = (pos < self.count) if reverse else (w >= points[:, 0])
        score = (1 - p) * field[rows, i] + p * field[rows, j]
        return Segment(np.where(legal, score, np.nan), i, j, p)

    def earn(self, price):
        return self.cut(self.cost, price, False)

    def pay(self, quality):
        return self.cut(self.hits, quality, True)
