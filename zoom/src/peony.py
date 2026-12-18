"""Nested paths through a finite set of literal displays. No answer key is used here."""

from dataclasses import dataclass

import numpy as np

from .azalea_scope import contains, spread
from .guten import WIDTHS, check

TOL = 1e-10
SIZE = len(WIDTHS)


def enrollment(names):
    check(len(set(names)) == len(names))
    return np.array(
        [
            j
            for j, k in enumerate(names)
            if k not in ("blank", "displaced") and not k.endswith(".unprotected")
        ],
        dtype="i",
    )


def link(a, b):
    # Rows are the earlier level. A larger display may fill gaps but may not drop words.
    return np.array([[contains(y, x) for y in b] for x in a], bool)


@dataclass(frozen=True)
class Graph:
    levels: tuple
    edges: tuple
    index: np.ndarray
    paths: np.ndarray

    @classmethod
    def make(cls, options, registered=None):
        check(len(options) > 0 and all(len(row) == SIZE for row in options))
        index = np.empty((len(options), SIZE), dtype="i")
        levels = []
        for h, width in enumerate(WIDTHS):
            nodes = {}
            for i, row in enumerate(options):
                d = row[h]
                if d not in nodes:
                    check(d == spread(d) and all(0 <= a < b for a, b in d))
                    check(sum(b - a for a, b in d) <= width)
                    nodes[d] = len(nodes)
                index[i, h] = nodes[d]
            levels.append(tuple(nodes))
        edges = tuple(link(u, v) for u, v in zip(levels, levels[1:], strict=False))
        good = np.ones(len(index), bool)
        for h, e in enumerate(edges):
            good &= e[index[:, h], index[:, h + 1]]
        # Independent choices are additional nodes but cannot count as a registered nested strategy.
        if registered is not None:
            registered = np.asarray(registered, bool)
            check(registered.shape == good.shape and good[registered].all())
            good &= registered
        ordered = index[good]
        check(len(ordered) > 0)
        return cls(tuple(levels), edges, index, np.unique(ordered, axis=0))

    @property
    def widths(self):
        return tuple(len(a) for a in self.levels)

    def verify(self, fields):
        check(len(fields) == SIZE)
        for n, f in zip(self.widths, fields, strict=True):
            check(f.shape == (n,) and np.isfinite(f).all())
        return fields

    def restrict(self, decision):
        # A node is viable exactly if there is both a prefix and a suffix through it.
        v = [np.asarray(b, dtype=bool).copy() for b in self.verify(decision)]
        for j, e in enumerate(self.edges):
            v[j + 1] &= np.any(v[j][:, None] & e, axis=0)
        for j in reversed(range(SIZE - 1)):
            v[j] &= np.any(v[j + 1][None, :] & self.edges[j], axis=1)
        check(all(x.any() for x in v) or all(not x.any() for x in v))
        return tuple(v)

    def all_nodes(self):
        return tuple(np.ones(n, bool) for n in self.widths)

    def count(self):
        ways = np.ones(self.widths[0], dtype=np.int64)
        for e in self.edges:
            check(int(ways.sum()) < np.iinfo("i8").max // e.shape[1])
            ways = ways @ e
        return int(ways.sum())

    def on_paths(self, fields):
        self.verify(fields)
        return np.column_stack([x[self.paths[:, h]] for h, x in enumerate(fields)])

    def total(self, fields, eligible=None, monotone=False):
        self.verify(fields)
        if eligible is None:
            eligible = self.all_nodes()
        self.verify(eligible)
        gain = np.where(eligible[0], fields[0], -np.inf)
        for j, e in enumerate(self.edges):
            valid = e & eligible[j + 1][None, :]
            if monotone:
                valid &= fields[j][:, None] <= fields[j + 1][None, :] + TOL
            gain = np.max(np.where(valid, gain[:, None], -np.inf), axis=0) + fields[j + 1]
        return float(gain.max())

    def drop(self, fields, eligible=None):
        self.verify(fields)
        if eligible is None:
            eligible = self.all_nodes()
        self.verify(eligible)
        cost = np.where(eligible[0], 0.0, np.inf)
        for j, e in enumerate(self.edges):
            legal = e & eligible[j + 1][None, :]
            penalty = np.maximum(cost[:, None], fields[j][:, None] - fields[j + 1][None, :])
            cost = np.min(np.where(legal, penalty, np.inf), axis=0)
        return float(cost.min())


def intersect(a, b):
    return tuple(np.logical_and(p, q) for p, q in zip(a, b, strict=True))


def whole_best(fields):
    return tuple(x >= x.max() - TOL for x in fields)


def feasible(g, ok):
    return bool(g.restrict(ok)[0].any())
