"""Allocate extra document encodings to a whole arrival block before observing scores."""

import numpy as np
from scipy.special import expit

from .acquire import critical, hinge, spend

MODES = ("uniform", "upside", "prob", "peak", "rank")
WIDTH = (8, 16, 32, 64, 96, 128, 256)


def fees(dense_inputs, kind):
    b = np.asarray(dense_inputs, dtype=np.int64)
    if b.ndim != 1 or not b.size or b.min() < 1:
        raise ValueError("Invalid source lengths")
    late = np.minimum(b + 1, 300)
    return {"dense": b, "late": late, "both": b + late}[kind]


class Offers:
    def __init__(self, base, anchors):
        base = np.asarray(base)
        anchors = np.asarray(anchors)
        if base.ndim != 2 or not np.isfinite(base).all() or len(base) == 0:
            raise ValueError("Expected finite scores")
        n, m = base.shape
        if (
            m < 32
            or anchors.ndim != 2
            or anchors.shape[0] != n
            or anchors.dtype.kind not in "iu"
            or anchors.min() < 0
            or anchors.max() >= m
        ):
            raise ValueError("Invalid anchors")
        self.base = base
        self.anchors = anchors
        self.order = np.argsort(-base, axis=1, kind="stable")
        self.rank = np.argsort(self.order, axis=1)
        self.p = expit(base.astype("d"))
        for k, w in [(8, 1), (32, 0.25)]:
            threshold = critical(self.p, np.full(n, k))
            value = hinge(self.p, threshold[:, None])
            if k == 8:
                self.value = value
            else:
                self.value += w * value
        self.price = {}

    def preferences(self, ix):
        j = (ix.start, ix.stop)
        if j not in self.price:
            self.price[j] = {
                "upside": self.value[ix].sum(0),
                "peak": self.value[ix].max(0),
                "prob": self.p[ix].sum(0),
                "rank": (1.0 / (8 + self.rank[ix])).sum(0),
            }
        return self.price[j]

    def admit(self, ix, owned, cost, mode, width):
        if mode not in MODES or width < 1 or owned.dtype != bool or owned.shape != cost.shape:
            raise ValueError("Check policy, prices or prior holdings")
        owned = owned.copy()
        owned[self.anchors[ix]] = True
        wanted = self.order[ix, :width]
        reference = owned.copy()
        reference[wanted] = True
        if mode == "uniform":
            return reference
        available = int(cost[reference & ~owned].sum())
        chosen = spend(self.preferences(ix)[mode], cost, available, owned)
        owned[chosen] = True
        if cost[owned].sum() > cost[reference].sum():
            raise AssertionError("Per-block budget exceeded")
        return owned

    def execute(self, cost, mode, width, block):
        n, m = self.p.shape
        view = np.zeros((n, m), bool)
        if block == 0:
            if mode != "uniform":
                raise ValueError("Local-only control must take a fixed list")
            np.put_along_axis(view, self.order[:, :width], True, axis=1)
            np.put_along_axis(view, self.anchors, True, axis=1)
            return view
        owned = np.zeros(m, bool)
        if block < 0:
            raise ValueError("Invalid batch")
        for a in range(0, n, block):
            ix = slice(a, min(n, a + block))
            owned = self.admit(ix, owned, cost, mode, width)
            view[ix] = owned
        return view
