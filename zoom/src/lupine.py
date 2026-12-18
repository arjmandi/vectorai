"""Normalized distributions and exact modes for all supported physical answer sets."""

from dataclasses import dataclass

import numpy as np

from .guten import check
from .mulberry import SIZE
from .native import extension


@dataclass
class Layout:
    position: np.ndarray
    costs: np.ndarray
    mask: np.ndarray
    witnesses: np.ndarray

    @classmethod
    def make(cls, page):
        pos = np.flatnonzero(page.costs > 0).astype("i")
        visible = page.legal[pos[:, None] + np.arange(2)]
        if len(page.windows):
            a = pos.searchsorted(page.windows).tolist()
        else:
            a = []
        on = []
        high = 0
        for lft, rgt in sorted(a, key=lambda pair: (pair[0], -pair[1])):
            if rgt <= high or lft == rgt:
                continue
            on.append((lft, rgt, max(high, lft)))
            high = rgt
        return cls(pos, page.costs[pos].astype("i"), visible, np.asarray(on, "i").reshape(-1, 3))

    def restore(self, pairs, offset=0):
        return tuple(
            (int(self.position[a - offset]), int(self.position[b - offset]) + 1) for a, b in pairs
        )

    def convert(self, unit):
        if not unit:
            return np.empty((0, 2), "i")
        positions = self.position.searchsorted(np.asarray(unit, "i") - [0, 1]).astype("i")
        check((positions < len(self.position)).all() and self.restore(positions) == unit)
        return positions


@dataclass
class Distribution:
    logz: np.ndarray
    marginals: np.ndarray
    probabilities: np.ndarray
    best: np.ndarray
    path: np.ndarray

    def choice(self, layout, offset, page, k):
        check(k in range(SIZE + 1) and np.isfinite(self.best[page, k]))
        return layout.restore(self.path[page, k - 1, :k], offset) if k else ()

    def mode(self, layout, offset, page):
        k = int(self.best[page, 1:].argmax()) + 1
        value = self.best[page, k]
        if np.isfinite(value):
            return self.choice(layout, offset, page, k), float(np.exp(value - self.logz[page]))
        return (), 0.0


@dataclass
class Space:
    costs: np.ndarray
    mask: np.ndarray
    ptr: np.ndarray
    wp: np.ndarray
    bounds: np.ndarray

    @classmethod
    def make(cls, entries):
        check(len(entries) > 0)
        ptr = np.cumsum([0] + [len(a.position) for a in entries], dtype="i")
        wp = np.cumsum([0] + [len(a.witnesses) for a in entries], dtype="i")
        return cls(
            np.concatenate([a.costs for a in entries]),
            np.concatenate([a.mask for a in entries]),
            ptr,
            wp,
            np.concatenate([a.witnesses + ptr[i] for i, a in enumerate(entries)]),
        )

    def solve(self, score, bias, limit=30, single=False, decode=False):
        mod = extension("lupine")
        f = mod.one if single else mod.six
        return Distribution(
            *f(self.costs, self.mask, self.ptr, self.wp, self.bounds, score, bias, limit, decode)
        )

    def verify(self, dist):
        expected = dist.probabilities @ np.arange(SIZE + 1)
        check(np.all(np.abs(dist.probabilities.sum(1) - 1) <= 1e-12))
        check((dist.marginals >= 0).all() and (dist.marginals <= 1 + 1e-11).all())
        check(not np.any(dist.marginals[~self.mask]))
        z = np.flatnonzero(np.diff(self.ptr) > 0)
        m = np.zeros((len(expected), 2))
        if z.size:
            m[z] = np.add.reduceat(dist.marginals, self.ptr[z], axis=0)
        err = float(np.abs(m - expected[:, None]).max())
        check(err < 1e-10)
        if dist.best.size:
            prob = np.exp(dist.best - dist.logz[:, None])
            check((prob <= dist.probabilities + 1e-12).all())
        return err
