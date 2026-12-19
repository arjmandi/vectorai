"""Replay checks for the two-stage policies. Supervised data enter only through scoring."""

import numpy as np

from .beacon import require
from .beacon_field import POWERS, SIZE
from .beacon_panel import result_table
from .lantern import CELL, categories
from .lantern_stage import FAMILIES, assemble, configurations, prediction, serve


def grid(y, est, tables, ledger, raw, key, **options):
    """Sweep on the design sample. Look up only the first purchase taken in each branch."""
    conditional = key in FAMILIES and FAMILIES[key][1] > 1
    law = prediction(est, tables, key) if conditional else None
    n = len(est.pointer)
    i = np.arange(n)

    def first_reply(rows, columns):
        return raw[rows, columns]

    # The design grid may reuse the same paid observation for many distinct rules.
    if conditional:
        h = law.states
        events = CELL[h][categories(y, raw)]
    for group in configurations(key, **options):
        s = group[0]
        if s.full or not conditional:
            actions = [serve(y, est, tables, setting, first_reply) for setting in group]
            masks = np.stack([q.mask for q in actions])
            start = np.stack([q.first for q in actions])
        else:
            _, site, plan = assemble(est, group, law)
            start = (site < 8).astype(np.int32)
            use = np.nonzero(site < 8)
            j = site[use]
            k = events[use[1], j]
            masks = np.zeros_like(site)
            masks[use] = POWERS[j] | plan[use[0], use[1], k]
        info = result_table(ledger, masks)
        info["first"] = start.mean(1)
        info["second"] = (SIZE[masks] - start).mean(1)
        info["extra"] = (SIZE[masks] > start).mean(1)
        info["grounded"] = (ledger.source[i, masks] * ledger.f1[i, masks]).mean(1)
        for t, g in enumerate(group):
            yield dict(
                **g.json(),
                price=g.price(),
                cutoff=g.cutoff(),
                **{a: float(v[t]) for a, v in info.items()},
            )


class Gate:
    """Expose exactly one observation for each purchased first passage."""

    def __init__(self, paid):
        self._data = paid
        self.request = None
        self.cost = 0

    def __call__(self, i, j):
        n, m, _ = self._data.shape
        require(
            self.request is None
            and i.shape == j.shape
            and i.ndim == 1
            and i.dtype.kind in "iu"
            and j.dtype.kind in "iu"
            and 0 <= i.min() <= i.max() < n
            and 0 <= j.min() <= j.max() < m
            and np.all(i[1:] > i[:-1]),
            "Invalid or repeated first lookup",
        )
        self.request = i.copy(), j.copy()
        q = self._data[i, j].copy()
        self.cost = float(q[:, 6].sum())
        return q

    def check(self, action):
        action.verify()
        if action.site is None or np.all(action.site == 8):
            require(self.request is None, "Unpaid query")
        else:
            require(self.request is not None, "Missing first observation")
            i, j = self.request
            require(
                np.array_equal(i, np.flatnonzero(action.site < 8))
                and np.array_equal(j, action.site[i])
                and np.all(action.mask[i] & POWERS[j]),
                "Wrong purchased position",
            )


def execute(y, est, tables, policy, raw, law=None):
    """Execute a frozen rule using a tracked callback and return a closed decision."""
    gate = Gate(raw)
    action = serve(y, est, tables, policy, gate, law)
    gate.check(action)
    return action, gate.cost


def check_selection(y, est, tables, settings, rows, ledger, raw):
    for (tag, rule), row in zip(settings, rows, strict=True):
        require(row["tag"] == tag, "Different selection")
        trace, _ = execute(y, est, tables, rule, raw)
        score = result_table(ledger, trace.mask[None, :])
        for key, z in score.items():
            require(abs(row[key] - z[0]) < 1e-12, "Selection mismatch")
        require(
            abs(row["first"] - trace.first.mean()) < 1e-12
            and abs(row["second"] - trace.more.mean()) < 1e-12
            and abs(row["extra"] - (trace.more > 0).mean()) < 1e-12,
            "Invalid cost",
        )
