"""Audit the unmodified semantic objective of a scheduled set without scanning all regions."""

import numpy as np


class Utility:
    def __init__(self, tree):
        self.x = tree
        self.tables = []
        for h in tree.bonuses:
            sizes = h.x[h.ptr[1:] - 1]
            first = np.r_[0, np.cumsum(sizes + 1)[:-1]]
            key = np.empty(len(sizes) + len(h.x))
            y = np.empty(len(key))
            starts = h.ptr[:-1] + np.arange(len(sizes))
            use = np.ones(len(key), bool)
            use[starts] = False
            key[use] = h.x + np.repeat(first, np.diff(h.ptr))
            key[starts] = first
            y[use] = h.y
            y[starts] = 0.0
            self.tables.append((h.node, first, key, y))

    def __call__(self, which):
        ix = np.asarray(which, int)
        if not len(ix):
            return 0.0
        if ix[0] < 0 or ix[-1] >= len(self.x.costs) or not (np.diff(ix) > 0).all():
            raise ValueError("Expected distinct ascending addresses")
        v = self.x.unary[ix].sum() + self.x.links[ix[:-1][np.diff(ix) == 1]].sum()
        cost = self.x.costs[ix]
        for group, first, where, curve in self.tables:
            node = group[ix]
            begin = np.r_[0, np.flatnonzero(np.diff(node)) + 1]
            used = np.add.reduceat(cost, begin)
            v += np.interp(first[node[begin]] + used, where, curve).sum()
        return v
