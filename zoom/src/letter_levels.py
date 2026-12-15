"""Price maps of source quotations. A query may reach multiple books."""

from dataclasses import dataclass

import numpy as np

from .coverage import OFFSETS
from .level_batch import compile_field
from .levels import audit


@dataclass
class Layout:
    ids: np.ndarray
    ptr: np.ndarray
    start: np.ndarray
    end: np.ndarray
    mass: np.ndarray
    points: int

    @classmethod
    def from_windows(cls, centers, mass):
        x = np.asarray(centers)
        z = np.asarray(mass)
        if (
            x.ndim != 2
            or x.dtype.kind not in "iu"
            or not x.size
            or x.min() < 2
            or x.max() >= 1000000000
            or z.shape != (*x.shape, len(OFFSETS))
        ):
            raise ValueError("Malformed sentence hypotheses")
        n, m = x.shape
        # The candidate union is the permitted textual domain. A hypothesis
        # never crosses a book boundary because its own proposal never did.
        x = x.astype("i8")
        step = x.max() + 4
        slots = np.arange(n) * step
        idx = (x + slots[:, None])[:, :, None] + np.arange(-2, 3)
        flat, rev = np.unique(idx.reshape(-1), return_inverse=True)
        ptr = np.r_[0, np.cumsum(np.bincount(flat // step, minlength=n))]
        location = rev.reshape(n, m, 5)[:, :, 0] - ptr[:-1, None]
        start = location[:, :, None].astype("i") + OFFSETS[:, 0].astype("i")
        end = start + OFFSETS[:, 1].astype("i")
        return cls(
            (flat % step).astype("i"),
            ptr.astype("i"),
            start.reshape(-1),
            end.reshape(-1),
            np.ascontiguousarray(z.reshape(-1), "d"),
            m * len(OFFSETS),
        )

    @property
    def n(self):
        return len(self.ptr) - 1

    def costs(self, words):
        return np.ones(len(self.ids)) if words is None else words[self.ids].astype("d")

    def fit(self, words=None, separate=True):
        return compile_field(
            self.costs(words),
            self.ptr,
            self.start,
            self.end,
            self.mass,
            np.arange(self.n + 1, dtype="i") * self.points,
            separate=separate,
        )

    def verify(self, level, words=None, subset=None):
        cost = self.costs(words)
        reports = []
        for i in np.arange(self.n) if subset is None else subset:
            a = slice(self.ptr[i], self.ptr[i + 1])
            e = slice(i * self.points, (i + 1) * self.points)
            active = self.mass[e] > 0
            edges = np.column_stack([self.start[e][active], self.end[e][active]])
            z = audit(level[a], cost[a], edges, self.mass[e][active])
            reports.append((i, z.residual, z.gap, z.balance))
        return np.array(reports)

    def marginal(self, words=None, fraction=False):
        adj = self.start.reshape(self.n, -1) + self.ptr[:-1, None]
        end = self.end.reshape(self.n, -1) + self.ptr[:-1, None]
        w = self.mass / (end - adj).ravel() if fraction else self.mass
        pos = np.bincount(adj.ravel(), weights=w, minlength=len(self.ids) + 1)
        neg = np.bincount(end.ravel(), weights=w, minlength=len(self.ids) + 1)
        total = np.cumsum(pos - neg)[:-1]
        return total / self.costs(words)

    def attained(self, picked):
        """Posterior utility at an arbitrary set, counting a requirement once."""
        missing = np.r_[0, np.cumsum(~picked, dtype="i4")]
        start = self.start.reshape(self.n, -1) + self.ptr[:-1, None]
        end = self.end.reshape(self.n, -1) + self.ptr[:-1, None]
        ok = missing[start] == missing[end]
        return np.einsum("ni,ni->n", ok, self.mass.reshape(self.n, -1))

    def matrix(self, picked):
        owner = np.repeat(np.arange(self.n), np.diff(self.ptr))[picked]
        lengths = np.bincount(owner, minlength=self.n)
        j = np.arange(len(owner)) - np.r_[0, np.cumsum(lengths)][owner]
        ids = np.full((self.n, max(1, int(lengths.max()))), -1, "i")
        ids[owner, j] = self.ids[picked]
        return ids

    def single(self, level, limits, words=None):
        width = int(np.diff(self.ptr).max())
        j = np.arange(width)
        ind = self.ptr[:-1, None] + j[None, :]
        real = ind < self.ptr[1:, None]
        index = np.where(real, ind, 0)
        costs = self.costs(words)
        scores = np.where(real, level[index], -np.inf)
        order = np.argsort(-scores, axis=1, kind="stable")
        ix = np.take_along_axis(index, order, axis=1)
        cost = np.where(real, costs[ix], 0)
        cumulative = cost.cumsum(1)
        first = cumulative - cost
        views = []
        for limit in limits:
            if limit < 0:
                raise ValueError("Invalid budget")
            take = real & (cumulative <= limit)
            picked = np.zeros(len(level), bool)
            picked[ix[take]] = True
            # This upper bound applies to the actual solution values, not the
            # direct marginal controls.
            upper = (np.clip(limit - first, 0, cost) * np.maximum(0, level[ix])).sum(1)
            views.append((picked, upper))
        return views

    def pooled(self, level, limits, words=None, confidence=None):
        v = level if confidence is None else level * np.repeat(confidence, np.diff(self.ptr))
        order = np.argsort(-v, kind="stable")
        cost = self.costs(words)[order]
        cum = np.cumsum(cost)
        value = np.maximum(0, v[order])
        high = np.r_[0.0, np.cumsum(cost * value)]
        views = []
        for limit in limits:
            budget = int(self.n * limit)
            if budget < 0:
                raise ValueError("Invalid budget")
            count = np.searchsorted(cum, budget, side="right")
            selected = np.zeros(len(level), bool)
            selected[order[:count]] = True
            upper = high[count]
            if count < len(order):
                upper += value[count] * (budget - (cum[count - 1] if count else 0))
            views.append((selected, float(upper)))
        return views
