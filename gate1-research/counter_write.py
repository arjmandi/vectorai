"""Independent state-only fits under one byte cap. No questions or second version."""

from time import perf_counter as clock

import numpy as np
from angular_bias import angular, inputs
from angular_wire import read, write
from counter_reader import METHODS, probability, tag
from relation_order import shortest
from relation_static import STATIC, fit, solve
from surface_public import context, embeddings
from turn_wire import initial
from turn_write import sq

MENU = tuple((profile, shift) for profile in ("active", "broad") for shift in (384, 0))
ARMS = (*METHODS, *STATIC)


def prepare(h, m, p, d, cap):
    start = clock()
    g, x, labels = angular(inputs(h, m, p, d, False), p, d, 2.0, 0.9, 1.0)
    region = shortest(g, p)
    choices = []
    for profile, shift in MENU:
        w, c = write(
            p,
            g,
            x,
            cap,
            region=region,
            level=1,
            gain=12,
            slope=24.0,
            profile=profile,
            shift=shift,
            divisor=128,
        )
        pkt = read(w, p)
        np.testing.assert_array_equal(g, pkt["g"])
        choices.append((w, c, pkt))
    energy = max(1e-10, sq(h - h.mean(0, dtype="f8")))
    return labels, energy, choices, clock() - start


def choose(h, m, p, public, method, prepared):
    tick = clock()
    labels, energy, candidates, pre = prepared
    choices = []
    for _, _, pkt in candidates:
        q, calls = probability(pkt, p, public, method)
        for soft in (False, True):
            x, idx = initial(pkt["g"], p, q, embeddings(m), soft)
            sse = sq(context(m, x) - h)
            mismatch = int((idx != labels).sum())
            choices.append(
                dict(
                    sse=sse,
                    mismatch=mismatch,
                    loss=sse / energy + mismatch / len(h),
                    calls=calls,
                    shift=pkt["shift"],
                    profile=pkt["profile"],
                    soft=soft,
                )
            )
    j = min(range(len(choices)), key=lambda i: choices[i]["loss"])
    w, c, _ = candidates[j // 2]
    buf = tag(w, method, choices[j]["soft"])
    elapsed = clock() - tick
    return buf, dict(
        index=j,
        rate=c,
        **choices[j],
        pre_s=pre,
        fit_s=elapsed,
        write_s=elapsed + pre,
        choices=choices,
    )


def writer(h, assets, cap):
    m, _, p, d, static, nets, public, _ = assets
    base = prepare(h, m, p, d, cap)
    out = {k: choose(h, m, p, public, k, base) for k in METHODS}
    for mode in STATIC:
        start = clock()
        w, rate = fit(h, static, nets, mode, cap)
        y = solve(w, static, nets)
        elapsed = clock() - start
        out[mode] = w, dict(rate=rate, sse=sq(y - h), pre_s=0.0, fit_s=elapsed, write_s=elapsed)
    return out
