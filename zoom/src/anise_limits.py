"""Reference-only lower bounds on words consumed by answer and earlier exposure."""

import numpy as np

from .azalea_scope import contains, spread
from .caraway_labels import visible_gold
from .caraway_scope import Scope
from .guten import WIDTHS, check


def minimum(intervals, limit):
    """Minimum length of a union of <=limit runs containing all required words."""
    check(1 <= limit)
    parts = spread(intervals)
    run = sum(b - a for a, b in parts)
    gaps = sorted(c - b for (a, b), (c, d) in zip(parts[:-1], parts[1:], strict=True))
    return run + sum(gaps[: max(0, len(parts) - limit)])


def price(scope, choices, limit, prior=()):
    if scope is None:
        return min(
            (minimum((*option, *prior), limit) for option in choices if option), default=10**9
        )
    paid = tuple(scope.close(a, b) for a, b in prior)
    return min(
        (
            minimum([*paid, *[scope.close(a, b) for a, b in option]], limit)
            for option in choices
            if option
        ),
        default=10**9,
    )


def limits(e, t, views, twin, pointer):
    options = tuple(visible_gold(t, e.ids)[0].values())
    answer = e.unit[pointer] if pointer >= 0 else ()
    wide = Scope.make(e.bits, "wide")
    out = {}
    for name, g in (
        ("raw", None),
        ("cue", Scope.make(e.bits, "cue")),
        ("wide", wide),
        ("sentence", Scope.make(e.bits, "sentence")),
    ):
        for k in (1, 3):
            cost = price(g, options, k)
            out[name + str(k)] = np.array(WIDTHS) >= cost
    pin = []
    if answer:
        a, b = wide.close(answer[0][0], answer[-1][1])
        if b - a <= WIDTHS[0]:
            pin = [(a, b)]
    out["pinned"] = np.array(WIDTHS) >= price(wide, options, 3, pin)

    def shown(z):
        return np.array([any(v and contains(p, v) for v in options) for p in z], bool)

    out["actual"] = shown(views)
    out["twin"] = shown(twin)
    out["inherited"] = np.array(
        [
            size >= price(wide, options, 3, tuple(pin) + (views[j - 1] if j else ()))
            for j, size in enumerate(WIDTHS)
        ]
    )
    check(
        (out["raw3"] >= out["cue3"]).all()
        and (out["cue3"] >= out["wide3"]).all()
        and (out["wide3"] >= out["sentence3"]).all()
        and (out["wide3"] >= out["pinned"]).all()
        and (out["pinned"] >= out["inherited"]).all()
        and (out["inherited"] >= out["actual"]).all()
        and (out["pinned"] >= out["twin"]).all()
    )
    out["lost"] = out["twin"] & ~out["actual"]
    out["prevented"] = out["twin"] & ~out["inherited"]
    out["recoverable"] = out["lost"] & out["inherited"]
    out["won"] = out["actual"] & ~out["twin"]
    out["n"] = np.ones(3, bool)
    out["text"] = np.full(3, bool(t.text))
    chain = ("text", "raw3", "cue3", "wide3", "pinned", "inherited", "actual")
    for k, i, j in zip(
        ("impossible", "cue_extra", "wide_extra", "pin_extra", "earlier_extra", "unplaced"),
        chain[:-1],
        chain[1:],
        strict=True,
    ):
        out[k] = out[i] & ~out[j]
    return np.array(list(out)), np.stack(list(out.values())).astype("i")
