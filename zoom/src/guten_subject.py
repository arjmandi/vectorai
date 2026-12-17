"""Evaluation only. Exact tests for complete containment in a window."""

from dataclasses import dataclass

import numpy as np

from .guten import WIDTHS, center, check


@dataclass(frozen=True)
class Subject:
    n: int
    # (first word, past last word, matching parent) for each valid occurrence.
    spans: tuple

    def __post_init__(self):
        check(len(self.spans) > 0 and self.n >= max(WIDTHS))
        for s in self.spans:
            check(sorted(set(s)) == list(s))
            check(all(0 <= i < j <= self.n and p >= 0 for i, j, p in s))

    def width(self):
        return np.array([min((j - i for i, j, _ in s), default=self.n + 1) for s in self.spans])

    def fits(self):
        return self.width()[:, None] <= WIDTHS

    def score(self, starts, widths=WIDTHS):
        """Query first, zero or more decision axes, width last."""
        a = np.asarray(starts)
        w = np.asarray(widths)
        check(a.ndim >= 2 and a.shape[-1] == len(w) and len(a) == len(self.spans))
        check(a.dtype.kind in "iu" and np.all(w > 0) and np.all((0 <= a) & (a + w <= self.n)))
        z = np.zeros_like(a, bool)
        for t, s in enumerate(self.spans):
            stop = a[t] + w
            for i, j, _ in s:
                z[t] |= (a[t] <= i) & (j <= stop)
        return z

    def events(self, data, anchor):
        """Midpoint training labels, nearest relative span and all centered credits."""
        left, right, parent = (data[k] for k in ("left", "right", "parent"))
        check(left.shape == right.shape == parent.shape == anchor.shape)
        check(len(anchor) == len(self.spans))
        active = np.zeros_like(anchor, dtype=bool)
        relative = np.zeros((*anchor.shape, 2), dtype="i4")
        local = np.floor(anchor).astype("i4")
        for t, s in enumerate(self.spans):
            error = np.full(anchor.shape[1], np.inf)
            for i, j, p in s:
                mid = (i + j - 1) * 0.5
                own = (left[t] <= mid) & (mid < right[t])
                check(np.all(~own | (p == parent[t])))
                active[t] |= own
                close = np.abs(mid - anchor[t])
                good = own & (close < error)
                error[good] = close[good]
                relative[t, good] = np.array([i, j]) - local[t, good, None]
        return active, relative, self.score(center(anchor, self.n))

    def parent_hit(self, ids):
        check(ids.ndim == 2 and len(ids) == len(self.spans))
        z = np.zeros_like(ids, dtype=bool)
        for t, s in enumerate(self.spans):
            for _, _, p in s:
                z[t] |= ids[t] == p
        return z


def lost(starts, widths=WIDTHS):
    a = np.asarray(starts)
    w = np.asarray(widths)
    check(a.ndim >= 1 and a.shape[-1] == len(w) and (np.diff(w) > 0).all())
    overlap = np.minimum((a + w)[..., :-1], (a + w)[..., 1:]) - np.maximum(a[..., :-1], a[..., 1:])
    n = w[:-1] - np.maximum(0, overlap)
    check(np.all((n >= 0) & (n <= w[:-1])))
    return n
