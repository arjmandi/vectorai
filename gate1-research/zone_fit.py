"""State-only selection for the paid two-zone menu. Development only."""

import hashlib
from time import perf_counter as clock

import numpy as np
from angular_bias import angular, inputs
from counter_reader import DIRECT, METHODS, probability
from number_fit import AIMS, costs, key, select
from relation_order import shortest
from relation_static import STATIC, fit, solve
from surface_public import context, embeddings
from turn_wire import initial
from turn_write import sq
from zone_planes import PLANS
from zone_wire import read, tag, write


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def prepare(h, m, p, d, cap):
    start = clock()
    g, x, labels = angular(inputs(h, m, p, d, False), p, d, 2.0, 0.9, 1.0)
    region = shortest(g, p)
    choices = []
    for profile, pattern in PLANS:
        w, c = write(p, g, x, cap, profile, pattern, region=region)
        pkt = read(w, p)
        np.testing.assert_array_equal(g, pkt["g"])
        if pkt["profile"] != profile or pkt["mask"] != pattern:
            raise ValueError("Mismatched paid plan")
        choices.append((w, c, pkt))
    energy = max(1e-10, sq(h - h.mean(0, dtype="f8")))
    return labels, energy, choices, clock() - start


def choose(h, m, p, public, method, prepared, flags):
    t = clock()
    labels, energy, candidates, pre = prepared
    choices = []
    for j, (_, _, pkt) in enumerate(candidates):
        q, calls = probability(pkt, p, public, method)
        for soft in (False, True):
            x, ids = initial(pkt["g"], p, q, embeddings(m), soft)
            loss = costs(context(m, x), h, energy, ids, labels, flags)
            choices.append(dict(plan=j, soft=soft, calls=calls, **loss))
    elapsed = clock() - t
    out = {}
    for aim in AIMS:
        t = clock()
        ix = select(choices, aim)
        w, rate, _ = candidates[ix // 2]
        buf = tag(w, method, choices[ix]["soft"])
        fit_s = elapsed + clock() - t
        out[aim] = (
            buf,
            dict(index=ix, rate=rate, pre_s=pre, fit_s=fit_s, write_s=pre + fit_s, **choices[ix]),
        )
    return out, choices


def writer(h, assets, cap, mask):
    m, _, p, d, static, nets, public = assets
    prep = prepare(h, m, p, d, cap)
    labels, energy, _, _ = prep
    sets = {a: {} for a in AIMS}
    traces = {}
    for name in METHODS:
        records, traces[name] = choose(h, m, p, public, name, prep, mask)
        for a in AIMS:
            sets[a][name] = records[a]
    for name in STATIC:
        start = clock()
        w, rate = fit(h, static, nets, name, cap)
        y = solve(w, static, nets)
        elapsed = clock() - start
        row = dict(rate=rate, sse=sq(y - h), pre_s=0.0, fit_s=elapsed, write_s=elapsed)
        for a in AIMS:
            sets[a][name] = (w, row)
    data = dict(
        choices=traces,
        digits=int(mask[labels].sum()),
        estimated=digest(labels.astype("<i4").tobytes()),
        center=energy,
        target=digest(h.tobytes()),
        energy=sq(h),
    )
    return sets, data


def policies(sets):
    modes = {}
    for a, out in sets.items():
        choices = {k: dict(sha256=digest(buf), write=rec) for k, (buf, rec) in out.items()}
        selected = min(DIRECT, key=lambda k: key(choices[k]["write"], a))
        modes[a] = dict(outcomes=choices, selected=selected)
    return modes
