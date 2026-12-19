"""One embedding input and one application. All policies must fit their own charged record."""

from time import perf_counter as clock

import numpy as np
from angular_bias import angular, inputs
from angular_wire import write as plain
from cavity_wire import MODES, PROFILES, predict, tag
from counter_reader import METHODS
from counter_screen import PROFILE
from modifier_wire import read as parse
from modifier_wire import write as redirect
from relation_static import STATIC, fit, solve
from surface_public import context, embeddings
from turn_wire import initial
from turn_write import sq

RATES = (448, 512)
MENU = (0, 1, 2, 4, 8)
POLICIES = {"a": "ordinary", "c": "omit"}
SEARCH = {
    f"{kind}_{name}": tuple((policy, j, name) for j in PROFILES)
    for kind, policy in POLICIES.items()
    for name in MODES
}
SEARCH.update({f"old_{name}": (("", "", name),) for name in METHODS})
REFERENCE = ("old_field", "a_field")
METHOD = "c_field"
DIRECT = tuple(name for name in SEARCH if name not in (METHOD, *REFERENCE))
ALL = (*SEARCH, *STATIC)
ELIGIBLE = (*DIRECT, *STATIC, "selector")


def prepare(h, m, p, d, bank, cap):
    start = clock()
    g, x, labels = angular(inputs(h, m, p, d, False), p, d, 2.0, 0.9, 1.0)
    w, rate = plain(p, g, x, cap, **PROFILE)
    frames = []
    for n in MENU:
        coded, plan = redirect(w, p, bank, x, n, "frequency")
        pkt, decoded = parse(coded, p, bank)
        if plan != decoded or not np.array_equal(g, pkt["g"]):
            raise ValueError("Inverse observations changed")
        frames.append((coded, pkt, plan["unused"]))
    center = sq(h - h.mean(0, dtype="f8"))
    return labels, center, rate, frames, clock() - start


def criterion(sse, classes, errors, center, n):
    # Lexicographic first objective. No source-specific locations are supplied.
    return classes, sse / max(1e-10, center) + errors / n


def choose(h, m, p, bank, public, prepared, arm, *, exhaustive=False):
    """Prune only a strictly worse first objective. Reuse identical lifts within this fit."""
    labels, center, rate, frames, pre = prepared
    start = clock()
    trace = []
    grid = SEARCH[arm]
    candidates = []
    for nb, (_, pkt, _) in enumerate(frames):
        for opt in grid:
            q, info = predict(opt, pkt, p, public)
            idx = p["groups"][pkt["g"], q.argmax(1)]
            errors = int((idx != labels).sum())
            classes = int((bank[idx, 0] != bank[labels, 0]).sum())
            candidates.append((classes, errors, nb, idx, opt, q, info))
    floor = min(x[0] for x in candidates)
    local = {}
    best = None
    lifts = 0
    skipped = 0
    for classes, errors, nb, idx, opt, q, info in candidates:
        buf, pkt, unused = frames[nb]
        for soft in (False, True):
            k = len(trace)
            if not exhaustive and classes > floor:
                trace.append([None, classes, errors])
                skipped += 1
                continue
            # Keys are exact bytes, specific to this one method on this one input.
            # The group sequence is common to all candidates and verified above.
            key = (soft, q.dtype.str, q.tobytes()) if soft else (soft, idx.dtype.str, idx.tobytes())
            if not exhaustive and key in local:
                sse = local[key]
            else:
                x, check = initial(pkt["g"], p, q, embeddings(m), soft)
                if not np.array_equal(check, idx):
                    raise ValueError("Inconsistent initial read")
                sse = sq(context(m, x) - h)
                lifts += 1
                local[key] = sse
            score = criterion(sse, classes, errors, center, len(h))
            trace.append([sse, classes, errors])
            if best is None or score < best[0]:
                best = (
                    score,
                    tag(buf, opt, soft),
                    dict(
                        index=k,
                        tail=MENU[nb],
                        soft=soft,
                        key=opt,
                        unused=unused,
                        rate=rate,
                        sse=sse,
                        classes=classes,
                        errors=errors,
                        **info,
                    ),
                )
    objective, wire, receipt = best
    elapsed = clock() - start
    return wire, dict(
        **receipt,
        loss=objective,
        pre_s=pre,
        fit_s=elapsed,
        write_s=pre + elapsed,
        trace=trace,
        lifts=lifts,
        skipped=skipped,
        identical=len(trace) - skipped - lifts,
    )


def writer(h, assets, cap, arms=ALL):
    m, _, p, d, static, nets, public, bank = assets
    out = {}
    base = prepare(h, m, p, d, bank, cap)
    for k in arms:
        if k in SEARCH:
            out[k] = choose(h, m, p, bank, public, base, k)
        else:
            t = clock()
            buf, rate = fit(h, static, nets, k, cap)
            y = solve(buf, static, nets)
            dt = clock() - t
            out[k] = buf, dict(rate=rate, sse=sq(y - h), pre_s=0.0, fit_s=dt, write_s=dt)
    return out
