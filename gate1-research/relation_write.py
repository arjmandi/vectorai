"""Fit independent candidates to contextual states without passage IDs, labels or prompts."""

from time import perf_counter as clock

import numpy as np
import relation_order
from confidence_blend import signal
from relation_law import posterior
from relation_wire import read, tag, write
from surface_public import context, embeddings
from turn_range import shortest
from turn_wire import initial
from turn_write import DESIGNS, sq


def prepare(h, m, p, d, cap, blend=0.7, designs=DESIGNS):
    t = clock()
    g, x, labels = signal(h, m, p, d, blend)
    energy = sq(h - h.mean(0, dtype="f8"))
    group = relation_order.shortest(g, p) if "order" in p else shortest(g, p["count"])
    candidates = []
    for level, gain in designs:
        w, c = write(p, g, x, cap, level=level, gain=gain, region=group)
        pkt = read(w, p)
        np.testing.assert_array_equal(g, pkt["g"])
        candidates.append((w, c, pkt))
    return dict(candidates=candidates, labels=labels, energy=energy, pre_s=clock() - t)


def choose(h, m, p, method, prior, public=None):
    start = clock()
    trials = []
    for w, c, pkt in prior["candidates"]:
        q, calls = posterior(pkt, p, public, method)
        for soft in (False, True):
            x, idx = initial(pkt["g"], p, q, embeddings(m), soft)
            error = sq(context(m, x) - h)
            mismatch = int((idx != prior["labels"]).sum())
            loss = error / max(1.0e-10, prior["energy"]) + mismatch / len(h)
            info = dict(
                loss=loss,
                sse=error,
                mismatch=mismatch,
                level=pkt["level"],
                gain=pkt["gain"],
                slope=pkt["slope"],
                profile=pkt["profile"],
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
