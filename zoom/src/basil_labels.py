"""Answer-key bounds after grading. Nothing in this module is a serving rule."""

import numpy as np

from .azalea_scope import spread
from .basil import close, levels, plan
from .caraway_scope import Scope
from .guten import check
from .saffron import components, promised

TAGS = (
    "all",
    "passage",
    "pointer",
    "word",
    "key",
    "wide",
    "cue",
    "all_prefix",
    "all_local",
    "all_long",
    "all_both",
)


def bounds(e, issued, reference, book):
    text, support, pairs = book
    guard = Scope.make(e.bits, "wide")
    cue = Scope.make(e.bits, "cue")
    units = e.ids.searchsorted(e.cs[:, :2])
    pin = components(e, issued)
    truth = set(t for v in support.values() for t in v)
    words = tuple(spread([(a, b) for a, b in z if a >= 0]) for z in reference)

    def promise(ls):
        return tuple(close(guard, promised(z, ls)) for z in reference)

    sources = promise(units)
    pointers = promise(pin)
    accepted = promise(truth)

    def merge(x, y):
        return tuple(spread(a + b) for a, b in zip(x, y, strict=True))

    all_units = merge(sources, pointers)
    key = merge(accepted, pointers)
    empty = ((), (), ())
    opportunities = sorted(set(close(guard, x) for x in text.values() if x))
    hypotheses = dict(
        all=all_units, passage=sources, pointer=pointers, word=words, key=key, wide=empty
    )
    out = {}
    seen = {}
    for name, u in hypotheses.items():
        if u not in seen:
            check(plan(u) is not None)
            seen[u] = levels(u, opportunities)
        out[name] = seen[u]
    out["cue"] = levels(empty, [close(cue, t) for t in text.values() if t])
    for name in ("prefix", "local"):
        out["all_" + name] = levels(all_units, opportunities, name)
    out["all_long"] = levels(all_units, [close(guard, t) for t in support.values() if t])
    out["all_both"] = levels(all_units, [close(guard, x + y) for x, y in pairs])
    check(tuple(out) == TAGS)
    for chain in (
        ("word", "all", "passage", "wide", "cue"),
        ("all", "key", "pointer", "wide"),
        ("all", "all_prefix", "all_local"),
        ("all_both", "all_long"),
        ("all_both", "all"),
    ):
        check(np.all(np.diff(np.array([out[k] for k in chain]), axis=0) >= 0))
    return np.array(list(out.values()), "i1")
