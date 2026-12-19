"""Causal callback for the numerical and learned decisions on unread passages."""

import numpy as np

from .alder import calculate
from .cedar import MAX, state
from .defer import ALLOWANCE, Purchased
from .guten import check


def acquire(prior, fetch, decide, maximum=MAX):
    """Decide receives the prior and the paid prefix. No original row index is passed."""
    s = np.asarray(prior, "d")
    check(s.ndim == 2 and len(s) > 0 and 0 < maximum < s.shape[1] and np.isfinite(s).all())
    index = np.argsort(-s, axis=1, kind="stable")
    initial = np.take_along_axis(s, index, axis=1)
    score = s.copy()
    turns = np.zeros(s.shape, "i2")
    have = np.zeros(len(s), "i4")
    active = np.arange(len(s))
    for k in range(1, maximum + 1):
        phase = []
        for i in np.unique(have[active]):
            rows = active[have[active] == i]
            check(0 <= i < maximum)
            known = score[rows[:, None], index[rows, :i]]
            amount = np.asarray(decide(initial[rows], known))
            check(
                amount.shape == (len(rows),)
                and amount.dtype.kind in "iu"
                and (amount >= 0).all()
                and (amount <= maximum - i).all()
            )
            mask = amount > 0
            phase.append((rows[mask], amount[mask]))
        ids = np.concatenate([a for a, _ in phase])
        pay = np.concatenate([b for _, b in phase])
        if not len(ids):
            break
        # Preserve the original ordering in the next neural batch.
        ix = np.argsort(ids, kind="stable")
        ids = ids[ix]
        pay = pay[ix]
        where, u = np.nonzero(np.arange(maximum)[None, :] < pay[:, None])
        a = ids[where]
        b = index[a, have[a] + u]
        check(not turns[a, b].any())
        value = np.asarray(fetch(a, b), "d")
        check(value.shape == a.shape and np.isfinite(value).all())
        score[a, b] = np.minimum(value, s[a, b] + ALLOWANCE)
        turns[a, b] = k
        have[ids] += pay
        active = ids[have[ids] < maximum]
        if not len(active):
            break
    check(np.array_equal(have, (turns > 0).sum(axis=1)))
    return Purchased(index, turns, score, have)


class Plan:
    def __init__(self, rule, bins, observe=None):
        self.rule = rule
        self.bins = bins
        self.observe = observe
        self.unknown = 0

    def __call__(self, prior, obtained):
        k = obtained.shape[1]
        rule = self.rule
        if (rule.family == "batch" and k > 0) or (rule.family == "twice" and k > 1):
            return np.zeros(len(prior), "i4")
        q = state(np.column_stack([obtained, prior[:, k:]]), k, rule.temperature, rule.horizon(k))
        result = calculate("enclose", q, rule, self.bins)
        demand = result.plan.copy()
        outside = demand < 0
        if outside.any():
            check(self.bins == 0)
            self.unknown += int(outside.sum())
            demand[outside] = calculate("merge", q.subset(outside), rule, 4096).plan
        if self.observe is not None:
            self.observe(k, q, result, demand)
        if rule.family == "twice" and k > 0:
            check(k == 1)
            return demand
        if rule.family == "batch":
            return demand
        return np.minimum(demand, 1)
