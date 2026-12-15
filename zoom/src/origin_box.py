"""Choose conditional entries until every requested membership is certified."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from .native import extension
from .origin_law import before, corrected, event_model, mixed

SETS = ((8, 1, 1), (32, 1, 1))
WORDS = ((1024, 1, 0), (256, 1, 0), (512, 0, 0), (1024, 0, 0), (1536, 0, 0))
VIEWS = {
    "sets": SETS,
    "single": WORDS[:1],
    "nested": WORDS[1:],
    "words": WORDS,
    "all": SETS + WORDS,
}


def expose(lo, hi, mid, words, views):
    r = np.asarray(views)
    c = np.asarray(words)
    if (
        r.ndim != 2
        or r.shape[1] != 3
        or r.dtype.kind not in "iu"
        or not len(r)
        or r.max() > 10**8
        or not np.isin(r[:, 1:], (0, 1)).all()
        or c.dtype.kind not in "iu"
        or not c.size
        or c.min() <= 0
        or c.max() > 10**8
    ):
        raise ValueError("Check sequence of budget triples and costs")
    return extension("origin_box").frontier(
        lo, hi, mid, c.astype("i", copy=False), *r.astype("i").T
    )


def observed(score, cost, group="all"):
    return expose(score, score, score, cost, VIEWS[group])[0]


@dataclass
class Used:
    show: np.ndarray
    paid: np.ndarray
    waves: np.ndarray
    unresolved: np.ndarray
    started: np.ndarray
    peak: np.ndarray
    guess: np.ndarray


class Envelope:
    def __init__(self, x, spec):
        if spec.simple or not spec.depth or spec.depth > x["prior"].shape[1]:
            raise ValueError("Expected active conditional law")
        self.spec = spec
        self.prior = np.asarray(x["prior"], "d")
        self.z = np.asarray(x["later"], "d")
        self.a = a = event_model(x, spec.law)
        if not (
            a.ndim == 2
            and a.shape == self.prior.shape == self.z.shape
            and np.isfinite(self.z).all()
            and np.isfinite(self.prior).all()
        ):
            raise ValueError("Invalid conditionals")
        s = spec.limit
        self.center = expit(self.z)
        self.lower = (expit(self.z - s) if s else 0) - self.center
        self.upper = (expit(self.z + s) if s else 1) - self.center
        self.start = a + before(a) * self.center
        self.prefix = np.column_stack([np.zeros(len(a)), np.cumsum(a[:, : spec.depth], axis=1)])
        self.reach = np.minimum(np.arange(a.shape[1]), spec.depth)

    def estimate(self, z):
        return mixed(z, self.prior, self.spec.alpha)

    def bound(self, value, levels):
        row = np.arange(len(value))[:, None]
        left = np.maximum(0, self.prefix[:, self.reach] - self.prefix[row, levels])
        pad = (levels < self.reach) * 2.5e-14
        low = value + left * self.lower - pad
        high = value + left * self.upper + pad
        return self.estimate(low), self.estimate(high), self.estimate(value)

    def change(self, resp, owner, start, pos):
        scores = np.asarray(resp, "d")
        if scores.shape != owner.shape or not np.isfinite(scores).all():
            raise ValueError("Missing or nonfinite connection")
        value = corrected(scores, self.z[owner, pos], self.spec.beta, self.spec.limit)
        return self.a[owner, start] * (value - self.center[owner, pos])


def read(x, cost, spec, observe, group="all", kind="sparse", waves=(1, 2, 4, 8, 16, 32)):
    """The callback can only see newly charged triples of request, origin, destination."""
    p = Envelope(x, spec)
    views = VIEWS[group]
    n, m = p.a.shape
    d = spec.depth
    levels = np.zeros((n, m), int)
    value = p.start.copy()
    asked = np.zeros(n, int)
    bill = np.zeros(n, int)
    started = np.zeros((n, d), bool)
    peak = np.zeros(n, int)
    failures = np.zeros((n, len(views)), int)
    live = np.ones(n, bool)
    limits = np.asarray(waves)
    if (
        limits.ndim != 1
        or not len(limits)
        or limits.dtype.kind not in "iu"
        or limits[0] < 1
        or np.any(limits[1:] <= limits[:-1])
        or limits[-1] < d
        or kind not in ("rows", "sparse", "full", "all", "two")
    ):
        raise ValueError("Invalid read schedule")
    if cost.shape != (n, m):
        raise ValueError("Need one word price per address")
    # Include exactly every eligible edge for full. The all control pays for the rectangle.
    if kind in ("full", "all"):
        q, r, j = np.nonzero(
            np.broadcast_to((np.arange(m) > np.arange(d)[:, None]) | (kind == "all"), (n, d, m))
        )
        ans = np.asarray(observe(q, r, j))
        if ans.shape != q.shape or not np.isfinite(ans).all():
            raise ValueError("Invalid conditional output")
        keep = j > r
        np.add.at(value, (q[keep], j[keep]), p.change(ans[keep], q[keep], r[keep], j[keep]))
        mid = p.estimate(value)
        used = np.bincount(q, minlength=n)
        return Used(
            observed(mid, cost, group), used, np.ones(n, int), failures, np.full(n, d), used, mid
        )

    for _ in range(d * m + 1):
        lo, hi, mid = p.bound(value, levels)
        show, uncertain, failed = expose(lo, hi, mid, cost, views)
        live = uncertain.any(1)
        if not np.any(live):
            return Used(show, bill, asked, failures, started.sum(1), peak, mid)
        if not np.array_equal(live, failed.any(1)):
            raise ArithmeticError("Invalid disagreement")
        failures += failed
        want = np.broadcast_to(live[:, None], (n, m)) if kind == "rows" else uncertain
        q, j = np.nonzero(want & (levels < p.reach))
        if len(np.unique(q)) != live.sum():
            raise ArithmeticError("Active question could not buy a response")
        old = levels[q, j]
        target = np.minimum(p.reach[j], limits[np.searchsorted(limits, old, side="right")])
        if kind == "two":
            # Use two waves at most per active destination column.
            target = np.where(old == 0, target, p.reach[j])
        size = target - old
        levels[q, j] = target
        e = np.repeat(np.arange(len(size)), size)
        row = q[e]
        dest = j[e]
        root = old[e] + np.arange(len(e)) - (size.cumsum() - size)[e]
        delta = p.change(observe(row, root, dest), row, root, dest)
        np.add.at(value, (row, dest), delta)
        per = np.bincount(row, minlength=n)
        bill += per
        peak = np.maximum(peak, per)
        asked += live
        started[row, root] = True
    raise ArithmeticError("Failed to finish finite schedule")
