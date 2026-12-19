"""Choose legal expanding windows, with an independent allowance-by-allowance optimizer."""

from dataclasses import dataclass

import numpy as np

from .route import grid, solve
from .route_watch import bounds


@dataclass
class Schedule:
    screens: np.ndarray
    value: np.ndarray


@dataclass
class Boundary:
    start: np.ndarray
    end: np.ndarray

    def __post_init__(self):
        if (
            self.start.dtype != bool
            or self.end.dtype != bool
            or self.start.ndim != 1
            or self.start.shape != self.end.shape
            or not len(self.start)
            or self.start[0]
            or self.end[-1]
        ):
            raise ValueError("Check forbidden boundaries")
        k = len(self.start)
        index = np.arange(k)
        self.lower = np.minimum.accumulate(np.where(self.start, k, index)[::-1])[::-1]
        self.upper = np.maximum.accumulate(np.where(self.end, -1, index)) + 1
        self.ok = np.triu(~(self.start[:, None] | self.end[None, :]))

    def close(self, x):
        """Endpoints are half open. Standardize empty to [0,0)."""
        p = np.asarray(x)
        if p.ndim < 1 or p.shape[-1] != 2 or p.dtype.kind not in "iu":
            raise ValueError("Expected integer half-open intervals")
        i, j = np.moveaxis(p.astype(int), -1, 0)
        if np.any(j < i) or np.any(i < 0) or np.any(j > len(self.start)):
            raise ValueError("Outside domain")
        a = self.lower[np.minimum(len(self.start) - 1, i)]
        b = self.upper[j - 1]
        return np.where(((a < b) & (i < j))[..., None], np.stack((a, b), -1), 0)

    def verify(self, x):
        p = np.asarray(x)
        k = len(self.start)
        if p.shape[-2:] != (k, 2) or not np.array_equal(self.close(p), p):
            raise ValueError("Check legality")
        a, b = np.moveaxis(p, -1, 0)
        keep = (b[..., :-1] == 0) | ((a[..., 1:] <= a[..., :-1]) & (b[..., :-1] <= b[..., 1:]))
        if np.any(p[..., -1, :] != [0, k]) or np.any(b - a > np.arange(1, k + 1)) or not keep.all():
            raise ValueError("Invalid nested schedule")

    def enlarge(self, x):
        """The caller is responsible for a monotone reward or accepts a restricted family."""
        score = grid(x)
        k = len(self.start)
        if score.shape[-1] != k:
            raise ValueError("Width mismatch")
        i, j = np.indices((k, k))
        a, b = self.lower[i], self.upper[j]
        values = np.where(a < b, score[..., np.minimum(a, k - 1), b - 1], 0.0)
        choice = solve(values)
        plans = self.close(bounds(choice.starts))
        self.verify(plans)
        return Schedule(plans, choice.value)

    def general(self, x):
        """Exact alternative for arbitrary scores. Empty has score zero."""
        s = grid(x)
        k = len(self.start)
        if s.shape[-1] != k:
            raise ValueError("Width mismatch")
        v = s.reshape(-1, k, k)
        n = len(v)
        index = np.arange(n)
        size = np.arange(k)[None, :] - np.arange(k)[:, None] + 1
        table = []
        prev = np.zeros_like(v)
        for w in range(1, k + 1):
            # Two cumulative maxima return max over rows >= i and cols <= j.
            score = np.where(self.ok & (size <= w), v + prev, -np.inf)
            table.append(score)
            larger = np.maximum.accumulate(score[:, ::-1, :], axis=1)[:, ::-1, :]
            prev = np.maximum(np.maximum.accumulate(larger, axis=2), 0.0)
        # The last selection is required even if its score is negative.
        total = table[-1][:, 0, k - 1]
        a = np.zeros(n, dtype=int)
        b = np.full(n, k, dtype=int)
        plan = np.zeros((n, k, 2), dtype=int)
        plan[:, -1, 1] = k
        i, j = np.indices((k, k))
        for t in range(k - 2, -1, -1):
            active = (i >= a[:, None, None]) & (j < b[:, None, None])
            sub = np.where(active, table[t], -np.inf).reshape(n, -1)
            key = sub.argmax(-1)
            valid = sub[index, key] >= 0
            a = np.where(valid, key // k, 0)
            b = np.where(valid, key % k + 1, 0)
            plan[:, t, :] = np.stack((a, b), -1)
        plan = plan.reshape((*s.shape[:-2], k, 2))
        self.verify(plan)
        return Schedule(plan, total.reshape(s.shape[:-2]))
