"""Evaluate families of causal thresholds without simulating irrelevant futures."""

import numpy as np

from .defer import ALLOWANCE, FAMILIES, fixed, menu
from .guten import check

KINDS = ("fixed", *FAMILIES)
POLICIES = [*[fixed(i) for i in range(33)], *menu()]
INDEX = {p.name: p for p in POLICIES}


class Budget:
    def __init__(self, initial, reply, work):
        a, b, w = map(np.asarray, (initial, reply, work))
        check(a.shape == b.shape == w.shape and a.ndim == 2 and a.shape[0] > 0 and a.shape[1] >= 1)
        check(
            np.isfinite(a).all() and np.isfinite(b).all() and w.dtype.kind in "iu" and (w > 0).all()
        )
        self.order = np.argsort(-a, axis=1, kind="stable")
        self.s = np.take_along_axis(a, self.order, axis=1)
        self.t = np.minimum(self.s + ALLOWANCE, np.take_along_axis(b, self.order, axis=1))
        self.top = np.maximum.accumulate(self.t, axis=1)
        self.cost = np.concatenate(
            (
                np.zeros((len(a), 1), "i8"),
                np.take_along_axis(w, self.order, axis=1).cumsum(1, dtype="i8"),
            ),
            axis=1,
        )

    def evaluate(self, policy):
        n, k = self.s.shape
        low, high = policy.minimum, policy.maximum
        gap = policy.step / 4
        check(high <= k)
        if policy.family == "fixed":
            return np.full(n, low, "i4"), np.full(n, int(high > 0), "i4")
        if policy.family == "initial":
            threshold = self.s[:, :1]
        elif policy.family == "second":
            threshold = self.top[:, low - 1 : low]
        else:
            check(policy.family == "next")
            threshold = self.top[:, low - 1 : high - 1]
        accept = self.s[:, low:high] >= threshold - gap
        # The right side cannot decrease and scores cannot increase.
        check((accept[:, 1:] <= accept[:, :-1]).all())
        j = low + accept.sum(1, dtype="i4")
        rounds = np.ones(n, "i4")
        if policy.family == "second":
            rounds += j > low
        elif policy.family == "next":
            rounds += j - low
        return j, rounds

    def trace(self, policy):
        j, r = self.evaluate(policy)
        cost = self.cost[np.arange(len(j)), j]
        return j, r, cost
