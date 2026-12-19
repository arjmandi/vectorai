"""Open-question writer. Receives only passage embeddings, a purpose and a byte cap."""

from time import perf_counter as clock

import numpy as np
import qa_direct
import qa_rate
from qa_head import inverse
from qa_law import Calibrated
from qa_wire import measure, observe, vote

FAMILIES = ("local", "once", "one", "fixed", "stack", "tied", "deep", "iter16", "field")
ALL = (*FAMILIES, *qa_direct.MODES)
PROFILES = ("active", "broad")


def sq(d):
    return float(np.sum(d.astype("f8") ** 2))


def quality(y, z, labels, reader, p, energy):
    dist = sq(z - y)
    pred = reader.labels(inverse(z, p))
    disagree = int((labels != pred).sum())
    return dict(sse=dist, disagree=disagree, loss=(dist / energy + disagree / len(y)))


def prepare(h, reader, p, cap):
    start = clock()
    x = observe(h, p)
    groups = vote(x, p)
    response = measure(x, groups, p) >= 0.0
    labels = reader.labels(inverse(h, p))
    energy = sq(h)
    setup = clock() - start
    choices = []
    for profile in PROFILES:
        stamp = clock()
        w, rate = qa_rate.encode(groups, response, p, profile=profile, cap=cap)
        choices.append((w, rate, profile, clock() - stamp))
    return labels, energy, choices, setup


def write(h, method, cap, reader, p, laws, static, base):
    start = clock()
    if method in qa_direct.MODES:
        w, rate = qa_direct.fit(h, static, method, cap)
        return w, dict(rate=rate, setup_s=0.0, fit_s=clock() - start)
    labels, energy, choices, setup = base
    pool = []
    for packet, rate, profile, _ in choices:
        tagged = qa_rate.relabel(packet, method)
        field = Calibrated(tagged, p, reader.model, laws)
        state = field.result()
        for hard in (False, True):
            name = method + ("_hard" if hard else "")
            z = field.hard_lift(state) if hard else field.lift(state)
            w = qa_rate.relabel(tagged, name)
            objective = quality(h, z, labels, reader, p, energy)
            pool.append((w, dict(**objective, profile=profile, hard=int(hard), rate=rate)))
    # Labels and the exact positions in the source are never serialized.
    extra = setup + sum(t for _, _, _, t in choices)
    j = min(range(len(pool)), key=lambda i: pool[i][1]["loss"])
    w, r = pool[j]
    return w, dict(
        **r, choices=[c["loss"] for _, c in pool], setup_s=extra, fit_s=clock() - start + extra
    )
