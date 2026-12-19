"""A causal audit and an incrementally refined decision for a fixed queue.

Only the callback sees unpurchased scores. Audited answers are always fully
corrected relative to the reference. Returning to a less precise setting uses
the original subset even if further scores have since been paid for.
"""

from dataclasses import dataclass

import numpy as np

from .audit_policy import candidate, strength, threshold, tie_break, trace
from .audit_run import Reader, panels, sample
from .rank_forecast import opening


@dataclass
class View:
    cap: int
    allowed: int
    bound: int
    mask: np.ndarray
    choice: np.ndarray
    acquired: int


class PaidSlider:
    def __init__(self, a, buy, band, rng, *, model=None, gamma=None):
        """Freeze features, a local order, a sample size and a simultaneous band."""
        self.band = band
        self.reader = Reader(a, buy)
        n, m = self.reader.n, self.reader.m
        if n != band.n or m < 2 or (model is None) == (gamma is None):
            raise ValueError("Check population, number of candidates and forecast")
        self.model = model
        self.gamma = gamma
        self.inspected = sample(band, rng)
        self.free = ~self.inspected
        self.price = np.full((n, m), -np.inf)
        self.depth = np.zeros((n, m), "i")
        self.scores = np.full((n, m), -np.inf)
        self.current = np.full(n, -1, "i")
        self.priority = np.full((n, m), np.inf)
        rows = np.flatnonzero(self.inspected)
        first = np.zeros((n, m), bool)
        first[rows] = True
        rest = np.flatnonzero(self.free)
        first[rest, opening(a)[rest, 0]] = True
        self.reader.apply(first)
        self.scores[first] = strength(a["prior"][first], self.reader.paid[first])
        self.price[first] = np.inf
        audited = trace(
            panels(a, self.inspected),
            lambda i, j: self.reader.paid[rows[i], j],
            model=model,
            gamma=gamma,
        )
        if not np.array_equal(audited.scores, self.scores[rows]):
            raise ArithmeticError("Survey replies changed")
        winner = audited.scores.argmax(1)
        h = (audited.order == winner[:, None]).argmax(1)
        ends = [
            (float(audited.offer[i, t]), int(rows[i]), int(t)) for i, t in enumerate(h) if t > 0
        ]
        self.ends = sorted(ends, key=lambda x: (x[0], -x[1], -x[2]))
        self._changed(rest)

    def _changed(self, rows):
        if not len(rows):
            return
        best = self.scores[rows].argmax(1)
        i = rows[(self.current[rows] != best) & ~self.reader.mask[rows].all(1)]
        if len(i):
            x = panels(self.reader.a, i)
            j = self.scores[i].argmax(1)
            if self.model is not None:
                v = candidate(x, j, self.reader.paid[i, j], self.model)
            else:
                v = threshold(x, self.scores[i, j], self.gamma)
            if not np.isfinite(v).all():
                raise ArithmeticError("Nonfinite priority")
            self.priority[i] = np.minimum(self.priority[i], v)
        self.current[rows] = best

    def _extend(self, cut):
        """Open at most one new candidate per active row per round."""
        pending = np.flatnonzero(self.free & ~self.reader.mask.all(1))
        while len(pending):
            values = np.where(self.reader.mask[pending], -np.inf, self.priority[pending])
            loc = values.argmax(1)
            price = self.priority[pending, loc]
            depth = self.reader.mask[pending].sum(1)
            keep = tie_break(price, pending, depth, cut)
            if not keep.any():
                return
            i, j = pending[keep], loc[keep]
            y = self.reader.request(i, j)
            self.scores[i, j] = strength(self.reader.a["prior"][i, j], y)
            self.price[i, j] = price[keep]
            self.depth[i, j] = depth[keep]
            self._changed(i)
            pending = i[~self.reader.mask[i].all(1)]

    def view(self, cap):
        """Serve the earliest admissible schedule prefix, using recorded reads."""
        allowed = self.band.exceptions(cap)
        n, m = self.scores.shape
        if allowed < 0:
            cut = (-np.inf, n, m)
            upper = 0
        elif allowed >= len(self.ends):
            cut = (np.inf, -1, -1)
            upper = self.band.upper(len(self.ends))
        else:
            cut = self.ends[allowed]
            upper = self.band.upper(allowed)
        self._extend(cut)
        mask = self.reader.mask & (
            (self.depth == 0) | tie_break(self.price, np.arange(n)[:, None], self.depth, cut)
        )
        if not mask.any(1).all() or upper > cap:
            raise ArithmeticError("Missing or unaffordable response")
        choice = np.where(mask, self.scores, -np.inf).argmax(1)
        upper = min(upper, int((~mask.all(1)).sum()))
        return View(cap, allowed, upper, mask, choice, int(self.reader.mask.sum()))
