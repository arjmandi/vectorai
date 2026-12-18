"""Reference-only tests of exact words after the entire display has been fixed."""

import numpy as np

from .caraway_scope import Scope
from .guten import check
from .kapok_learn import FAMILIES
from .kapok_targets import match
from .lupine_grade import header
from .moringa import SCALE
from .moringa_layout import (
    CASES,
    FAMILY,
    FOCUS,
    METHODS,
    OWNER,
    PASSES,
    PRIMARY,
    SCHEDULE,
    Method,
)
from .oregano_place import audit, included, pin
from .oregano_zoom import COSTS, targets

NESTED = np.array([m.nested for m in METHODS])
FIRST = METHODS.index(Method(PRIMARY, "cross", "first"))
LIMITS = np.array([c.limit for c in CASES])
TRANSITIONS = (
    "moved",
    "gained",
    "lost",
    "named_gain",
    "named_loss",
    "protected",
    "unavailable",
    "changed_value",
)
MULTI = ("text", "support", "both", "correct")
MEASURES = ("text", "support", "both", "located", "delivered", "correct")
CHECKPOINTS = tuple(
    (j, h)
    for j, sl in enumerate(PASSES)
    for h in (("1",) if sl.stop - sl.start == 1 else ("1", "5", "9", "17", "adaptive"))
)
TRACE = (
    "lower",
    "upper",
    "gap",
    "max_gap",
    "zero",
    "tolerance",
    "better",
    "gain",
    "calls",
    "sweeps",
    "outside",
    "tv",
    "pinned",
    "moved_units",
    "gain48",
    "gain112",
    "gain224",
)


def position(p, b, r, d, truth, winners, cut):
    idx, score, _, _, support = r
    check(np.array_equal(support, b.support) and np.array_equal(d["selected"], idx[winners]))
    check(np.array_equal(d["issued"], score[winners, 0] >= cut[winners, 0]))
    runs = d["runs"]
    text, long, both = targets(runs, truth, p.ids)
    present = np.zeros_like(text)
    costs = np.zeros((*text.shape, len(COSTS)), "i")
    scopes = {k: Scope.make(p.bits, k) for k in ("cue", "wide")}
    for j, c in enumerate(CASES):
        x = np.flatnonzero(OWNER == j)
        g = scopes[c.guard]
        top = b.unit(d["selected"][FAMILIES.index(c.family)])
        lock = [] if c.rule == "unpinned" else pin(g, top, c.limit)
        check(bool(lock) == bool(d["locked"][j]))
        seen = runs[x]
        inside = included(seen, top)
        check(not lock or inside.all())
        present[x] = inside
        words, n, retained = audit(seen, p.ids, g, NESTED[x], [(lock, np.arange(len(x)))])
        check((n <= LIMITS[j]).all())
        costs[x, :, 0] = words
        costs[x, :, 1] = n
        costs[x, 1:, 2] = ~retained
        costs[x, :, 3] = words == 0
    delivered = present & d["issued"][FAMILY, None]
    right = match(b, truth)[d["selected"]]
    correct = delivered & right[FAMILY, None]
    check((correct <= text).all())
    measures = np.stack([text, long, both, present, delivered, correct])
    check((np.diff(measures[:, NESTED].astype("i"), axis=2) >= 0).all())
    multi = bool(header(truth)[4])
    a, z = FIRST, FOCUS
    lock = bool(d["locked"][CASES.index(PRIMARY)])
    transition = np.stack(
        [
            (runs[a] != runs[z]).any((1, 2)),
            text[z] & ~text[a],
            text[a] & ~text[z],
            correct[z] & ~correct[a],
            correct[a] & ~correct[z],
            np.full(3, lock),
            np.full(3, not lock),
            d["value"][z] != d["value"][a],
        ]
    )
    check((transition[1:5] <= transition[0]).all())
    return measures, costs, multi, transition


def trace(d):
    """Pure count replay. The full-cap runs pay the complete timing bill."""
    h = d["history"]
    check(h.ndim == 3 and h.shape[1:] == (PASSES[-1].stop, 10))
    n = len(h)
    v = np.empty((n, len(CHECKPOINTS), len(TRACE)), "d")
    t = np.arange(n)
    for i, (j, label) in enumerate(CHECKPOINTS):
        c, kind = SCHEDULE[j]
        spec = PASSES[j]
        path = h[:, spec].astype("i8")
        gap = path[:, :, 3] - path[:, :, :3].sum(2)
        check((gap >= 0).all() and (np.diff(gap, axis=1) <= 0).all())
        if label == "adaptive":
            yes = gap * 1000 <= SCALE
            step = np.where(yes.any(1), yes.argmax(1), len(path[0]) - 1)
        else:
            step = np.full(n, int(label) - 1)
        cost = path[t, step]
        exact = gap[t, step]
        raw = cost[:, :3]
        delta = raw - path[:, 0, :3]
        change = delta.sum(1)
        check((change >= 0).all())
        if label != "1" or kind not in ("parts", "cycle"):
            key = METHODS.index(Method(c, kind, "first" if label == "1" else label))
            check(np.array_equal(d["value"][:, key], raw))
        else:
            check(np.array_equal(d["value"][:, FIRST], raw))
        outside, tv = d["stats"][:, FAMILIES.index(c.family)].T
        pinned = d["locked"][:, CASES.index(c)]
        moved = np.where(np.arange(path.shape[1])[None] < step[:, None], path[:, :, 6], 0).sum(1)
        v[:, i] = np.column_stack(
            [
                raw.sum(1) / SCALE,
                cost[:, 3] / SCALE,
                exact / SCALE,
                exact / SCALE,
                exact == 0,
                exact * 1000 <= SCALE,
                change > 0,
                change / SCALE,
                cost[:, 5],
                step + 1,
                outside,
                tv,
                pinned,
                moved / SCALE,
                delta / SCALE,
            ]
        )
    return v


def summary_trace(k, v):
    rows = []
    for i, (j, label) in enumerate(CHECKPOINTS):
        c, kind = SCHEDULE[j]
        q = v[:, i]
        totals = q.sum(0)
        data = {}
        for h, key in enumerate(TRACE):
            if key == "max_gap":
                data[key] = float(q[:, h].max())
            elif key in ("zero", "tolerance", "better", "pinned", "sweeps", "calls"):
                data[key] = int(totals[h])
            else:
                data[key] = float(totals[h] / len(q))
        check(abs(data["upper"] - data["lower"] - data["gap"]) < 1e-10)
        rows.append(
            dict(part=k, family=c.family, rule=c.rule, kind=kind, step=label, n=len(q), **data)
        )
    return rows
