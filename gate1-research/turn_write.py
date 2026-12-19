"""One source at a time. Every reader gets the same budget and candidate geometries."""

from time import perf_counter as clock

import numpy as np
import turn_neural_fit
import turn_public
import turn_train
from drop_planes import responses
from qa_flow import probability
from qa_head import norm
from qa_rate import combine
from surface_fit import objects
from surface_map import project
from surface_observe import votes
from surface_public import context, directions, embeddings, nearest
from surface_regions import load
from turn_range import shortest
from turn_static import STATIC, fit, solve
from turn_wire import METHODS, initial, posterior, read, tag, write

DESIGNS = ((0, 6), (1, 6), (1, 12))
MODES = (*METHODS, *STATIC)


def shared():
    m, tok, p, d = objects()
    p = combine({**p, **load(), **turn_public.assets()})
    return (
        m,
        tok,
        p,
        d,
        turn_train.arrays(),
        {b: turn_neural_fit.loaded(b) for b in turn_train.RATES},
    )


def sq(x):
    return float(np.sum(x * x, dtype="f8"))


def prepare(h, m, p, d, cap, rate):
    t = clock()
    u, a, e = project(h, m, p, d)
    g = votes(a, probability(-e / 4.0), p)
    v = norm(0.65 * directions(h, p) + 0.35 * u)
    x = responses(g, v, d, p)
    y = nearest(u, d)
    energy = sq(h - h.mean(0, dtype="f8"))
    group = shortest(g, p["count"])
    candidates = []
    for level, gain in DESIGNS:
        w, c = write(
            p, g, x, cap, level=level, gain=gain, slope=6.0 if rate == 16 else 12.0, region=group
        )
        pkt = read(w, p)
        np.testing.assert_array_equal(g, pkt["g"])
        candidates.append((w, c, pkt))
    return dict(candidates=candidates, labels=y, energy=energy, pre_s=clock() - t)


def choose(h, m, p, method, prior):
    if method not in METHODS:
        raise ValueError("Unknown observation model")
    start = clock()
    trials = []
    for w, c, pkt in prior["candidates"]:
        q, calls = posterior(pkt, p, method)
        for soft in (False, True):
            x, idx = initial(pkt["g"], p, q, embeddings(m), soft)
            z = context(m, x)
            error = sq(z - h)
            mismatch = int((idx != prior["labels"]).sum())
            # The input is H. No gold labels, spans, questions or other versions.
            loss = error / max(1.0e-10, prior["energy"]) + mismatch / len(h)
            info = dict(
                loss=loss,
                sse=error,
                mismatch=mismatch,
                level=pkt["level"],
                gain=pkt["gain"],
                slope=pkt["slope"],
                soft=soft,
                alpha=pkt["alpha"],
                calls=calls,
            )
            trials.append((tag(w, method, soft), c, info))
    i = min(range(len(trials)), key=lambda i: trials[i][2]["loss"])
    w, c, sel = trials[i]
    elapsed = clock() - start
    return w, dict(
        index=i,
        rate=c,
        **sel,
        pre_s=prior["pre_s"],
        fit_s=elapsed,
        write_s=elapsed + prior["pre_s"],
        choices=[i[2]["loss"] for i in trials],
    )


def direct(h, static, nets, method, cap):
    start = clock()
    w, c = fit(h, static, nets, method, cap)
    z = solve(w, static, nets)
    elapsed = clock() - start
    return w, dict(rate=c, sse=sq(z - h), pre_s=0.0, fit_s=elapsed, write_s=elapsed)


def writer(h, assets, cap, rate):
    m, _, p, d, static, nets = assets
    prior = prepare(h, m, p, d, cap, rate)
    out = {}
    for method in METHODS:
        out[method] = choose(h, m, p, method, prior)
    for method in STATIC:
        out[method] = direct(h, static, nets, method, cap)
    return out
