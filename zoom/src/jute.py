"""Exact preference sweep over six ordered alternatives, including isolated ties."""

from dataclasses import dataclass

import numpy as np

from .guten import check
from .oregano import K

SCALE = 1 << 25
UNIT = 120 * SCALE
FAR = 1 << 55
NEG = -(1 << 40)
POLICIES = ("list", "pair")


def encode(scores):
    """The clipped logits are binary16 differences, possibly divided by two."""
    valid = np.isfinite(scores)
    check(np.all(valid | np.isneginf(scores)) and (np.abs(scores[valid]) < 1024).all())
    vals = np.where(valid, scores * SCALE, NEG)
    z = vals.astype("i8")
    check(np.array_equal(z, vals))
    return z


def slopes(kind):
    check(kind in POLICIES)
    g = np.arange(K, dtype="i8")
    return g if kind == "pair" else np.minimum(g, 1)


@dataclass
class Sweep:
    score: np.ndarray
    key: np.ndarray
    g: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    ok: np.ndarray

    @classmethod
    def make(cls, z, key, kind):
        z = np.asarray(z, dtype="i8")
        key = np.asarray(key, dtype="i8")
        check((key >= 0).all() and (key < 1 << 29).all())
        check(z.ndim == 2 and z.shape[1] == K and z.shape == key.shape)
        check(np.all((z == NEG) | (np.abs(z) < 1024 * SCALE)))
        check(np.all(np.diff(np.sort(key, axis=1), axis=1) > 0))
        left = np.full_like(z, -FAR)
        right = np.full_like(z, FAR)
        ok = z != NEG
        g = slopes(kind)
        for k in range(K):
            for j in range(K):
                if k == j:
                    continue
                d = int(g[k] - g[j])
                available = z[:, j] != NEG
                later = (key[:, k] > key[:, j]).astype("i8")
                if d == 0:
                    ok[:, k] &= (
                        ~available | (z[:, k] > z[:, j]) | ((z[:, k] == z[:, j]) & (later == 0))
                    )
                else:
                    point = (z[:, j] - z[:, k]) * (120 // d)
                    check((point % 2 == 0).all() and (abs(point) < FAR // 8).all())
                    if d > 0:
                        left[available, k] = np.maximum(left[:, k], point + later)[available]
                    else:
                        right[available, k] = np.minimum(right[:, k], point - later)[available]
        ok &= left <= right
        check(np.array_equal(ok.any(1), (z != NEG).any(1)))
        return cls(z, key, g, left, right, ok)

    def candidates(self):
        low = self.lo[self.ok & (self.lo > -FAR)]
        high = self.hi[self.ok & (self.hi < FAR)]
        ends = np.unique(np.r_[low - low % 2, high + high % 2])
        if not len(ends):
            return np.array([0], "i8")
        return np.unique(
            np.r_[0, ends, (ends[1:] + ends[:-1]) // 2, ends[0] - UNIT, ends[-1] + UNIT]
        )

    def active(self, t):
        check(isinstance(t, (int, np.integer)) and abs(int(t)) < FAR // 4)
        indicator = self.ok & (self.lo <= t) & (t <= self.hi)
        check(np.array_equal(indicator.sum(1), self.ok.any(1)))
        return indicator

    def choice(self, t):
        y = self.active(t)
        x = 120 * self.score + int(t) * self.g
        x = np.where(self.score != NEG, x, -FAR * 8)
        m = np.where(x == x.max(1, keepdims=True), self.key, 1 << 30)
        label = m.argmin(1)
        valid = y.any(1)
        check(y[valid, label[valid]].all())
        return np.where(valid, label, -1)

    def totals(self, t, values):
        """One vector of integer counters for every shift with one range add per line."""
        check(t.ndim == 1 and (np.diff(t) > 0).all())
        check(values.shape[:2] == self.ok.shape and values.dtype.kind in "ibu")
        add = np.zeros((len(t) + 1, 1 + values.shape[2]), dtype="i8")
        x = np.column_stack([np.ones(self.ok.sum(), dtype="i8"), values[self.ok]])
        a = np.searchsorted(t, self.lo[self.ok])
        b = np.searchsorted(t, self.hi[self.ok], side="right")
        np.add.at(add, a, x)
        np.add.at(add, b, -x)
        out = add.cumsum(0)
        check((out[-1] == 0).all() and np.all(out[:-1, 0] == self.ok.any(1).sum()))
        return out[:-1, 1:]


def select(values, t, metric=0):
    """First criterion counts correct answers. Second counts correct ones also correct at zero."""
    check(values.shape[0] == len(t) and t.ndim == 1)
    return int(
        np.lexsort((t, np.abs(t), t != 0, values[:, -1], -values[:, -2], -values[:, metric]))[0]
    )
