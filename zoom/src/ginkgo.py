"""Reference-only feasibility and decomposition at each legal width."""

import numpy as np

from .almond_panel import READERS
from .azalea_scope import spread
from .caraway_labels import visible_gold
from .caraway_scope import Scope
from .chervil import original_spans
from .guten import WIDTHS, check

GUARDS = ("cue", "wide", "sentence")
TASKS = ("text", "long", "both")
RANKS = (1, 4, 8, 16)
KINDS = ("parent", "crop")
EXACT = ("address", "four", "six")
OPTIONS = ("cue_free", "cue_keep", "mixed_free", "mixed_keep")
FROZEN = ("shared", "local", "shared")
LIMITS = (
    *(k + "_" + s for k in TASKS for s in GUARDS),
    *(a + "_" + str(n) for a in KINDS for n in RANKS),
    *("pointer_" + k for k in EXACT),
)
OBSERVED = (*OPTIONS, "address_fixed")
PROBES = (*LIMITS, *OBSERVED)
INF = 10**12


def minimum(intervals, limit=3):
    check(limit >= 1)
    if not intervals:
        return INF
    v = spread(intervals)
    gaps = sorted((t[0] - s[1] for s, t in zip(v[:-1], v[1:], strict=True)), reverse=True)
    return v[-1][1] - v[0][0] - sum(gaps[: limit - 1])


def price(unit, guard):
    return minimum([guard.close(*t) for t in unit])


def possible(options, guard):
    cost = min((price(v, guard) for v in options if v), default=INF)
    return np.asarray(WIDTHS) >= cost


def caps(entries, truth):
    check(len(entries) == len(READERS))
    e = entries[-1]
    texts, sources, both = visible_gold(truth, e.ids)
    a = {}
    supports = [spread(x + y) for x, y in both]
    for policy in GUARDS:
        guard = Scope.make(e.bits, policy)
        for label, options in zip(TASKS, (texts.values(), sources.values(), supports), strict=True):
            a[label + "_" + policy] = possible(options, guard)
        if policy == "wide":
            wide = guard
    for name, c in zip(KINDS, (1, 3), strict=True):
        for cap in RANKS:
            lo, hi = e.src[:cap, c : c + 2].T
            units = [v for v in texts.values() if v and ((lo <= v[0][0]) & (hi >= v[-1][1])).any()]
            a[name + "_" + str(cap)] = possible(units, wide)
    choices = set()
    for j, key in ((5, "address"), (2, "four"), (0, "six")):
        if texts:
            for x in entries[j : {"address": 6, "four": 5, "six": 2}[key]]:
                choices.update(original_spans(e.ids, u) for u in x.unit)
        a["pointer_" + key] = possible((v for k, v in texts.items() if k in choices), wide)
    for route in (
        *[[t + "_" + p for p in GUARDS] for t in TASKS],
        *[["text_" + p, "both_" + p] for p in GUARDS],
        *[["long_" + p, "both_" + p] for p in GUARDS],
        *[["text_wide", *[k + "_" + str(n) for n in reversed(RANKS)]] for k in KINDS],
        *[["parent_" + str(n), "crop_" + str(n)] for n in RANKS],
        ["crop_16", "pointer_six", "pointer_four", "pointer_address"],
    ):
        for u, v in zip(route[:-1], route[1:], strict=True):
            check(np.all(a[u] >= a[v]), f"Incompatible bounds {u} and {v}")
    z = np.stack([a[t] for t in LIMITS])
    check(np.all(z[:, 1:] >= z[:, :-1]))
    return z.astype("i1")


def fixed(labels, hits):
    index = {x: i for i, x in enumerate(labels)}
    v = [
        np.column_stack(
            [
                hits[:, index["almond_" + reader + "_direct_independent_" + arm], j]
                for j, reader in enumerate(FROZEN)
            ]
        )
        for arm in OPTIONS
    ]
    v.append(hits[:, index["almond_address_average_half_mixed_keep"]])
    return np.stack(v, axis=1).astype("i1")


def effects(visible):
    a, b, c, d, _ = (np.asarray(z, float) for z in np.moveaxis(visible, -2, 0))
    guard = 0.5 * ((c - a) + (d - b))
    nest = 0.5 * ((b - a) + (d - c))
    check(np.allclose(guard + nest, d - a, rtol=0, atol=1.0e-12))
    return np.stack([guard, nest, d - a, d - c - b + a], axis=-2)


def crossing(primary, rival, upper):
    a, b, o = [np.asarray(x, bool) for x in (primary, rival, upper)]
    check(a.shape == b.shape == o.shape and np.all(a <= o))
    fixed = b & ~o
    avoidable = b & o & ~a
    wins = a & ~b
    available = o & ~b
    check(int((b.sum() - int(a.sum()))) == int(fixed.sum() + avoidable.sum() - int(wins.sum())))
    return dict(
        blocked=int(fixed.sum()),
        lost=int(avoidable.sum()),
        won=int(wins.sum()),
        outside=int(available.sum()),
        needed=int(fixed.sum()) + 1,
    )
