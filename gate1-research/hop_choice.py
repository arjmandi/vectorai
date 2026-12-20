"""One full-context writer. Every conditional method gets the same endpoint choices."""

from time import perf_counter as clock

import numpy as np
from cavity_wire import predict
from front_write import encode, observe
from modifier_wire import read
from relation_static import STATIC, fit, solve
from string_wire import KEYS, SETTINGS, decode_choice, retained, tag
from surface_public import context, embeddings
from turn_write import sq

ARMS = ("field", "single", *(k for k in KEYS if k not in ("field", "single")), *STATIC)
DIRECT = ARMS[1:]
RIVALS = (*DIRECT, "selector")
RATES = ("fixed", "floor")


def cap(n, rate):
    if not 1 <= n <= 1536 or rate not in RATES:
        raise ValueError("Invalid input or rate")
    return 2048 if rate == "fixed" else 32 + (10 * n + 7) // 8


def static_fit(h, static, nets, arm, size):
    t = clock()
    buf, rate = fit(h, static, nets, arm, size)
    x = solve(buf, static, nets)
    loss = sq(x - h)
    dt = clock() - t
    return buf, dict(
        rate=rate,
        sse=loss,
        options=[loss],
        setting="static",
        pre_s=0.0,
        fit_s=dt,
        write_s=dt,
        lifts=1,
        calls=0,
    )


def conditional(h, assets, frame, arm):
    m, _, p, _, _, _, public, _, transitions = assets
    raw, rate, pre, pkt = frame
    start = clock()
    q, info = predict(KEYS[arm], pkt, p, public)
    initial = predict(KEYS["prior"], pkt, p, public)[0] if retained(arm) else None
    groups = p["groups"][pkt["g"]]
    lifts = {}
    scores = []
    for setting in SETTINGS:
        ids, _ = decode_choice(q, initial, groups, transitions, arm, setting)
        key = ids.tobytes()
        if key not in lifts:
            lifts[key] = sq(context(m, embeddings(m)[ids]) - h)
        scores.append(lifts[key])
    i = int(np.argmin(scores))
    buf = tag(raw, arm, SETTINGS[i])
    dt = clock() - start
    return buf, dict(
        rate=rate,
        sse=scores[i],
        options=scores,
        setting=SETTINGS[i],
        pre_s=pre,
        fit_s=dt,
        write_s=pre + dt,
        lifts=len(lifts),
        calls=info["calls"],
    )


def prepare(h, assets, size):
    m, _, p, d, _, _, _, bank, _ = assets
    start = clock()
    signals, trace = observe(h, m, p, d)
    g, x, _, _ = signals["checked"]
    raw, rate, _ = encode(g, x, p, bank, size)
    pkt, _ = read(raw, p, bank)
    if not np.array_equal(pkt["g"], g):
        raise ValueError("Paid regions changed")
    return (raw, rate, clock() - start, pkt), trace


def writer(h, assets, size):
    _, _, _, _, static, nets, *_ = assets
    frame, trace = prepare(h, assets, size)
    records = {}
    for k in ARMS:
        if k in STATIC:
            buf, report = static_fit(h, static, nets, k, size)
        else:
            buf, report = conditional(h, assets, frame, k)
        if not np.isfinite(report["options"]).all() or len(buf) != size:
            raise ValueError("Nonfinite or over budget")
        records[k] = (buf, report)
    winner = min(DIRECT, key=lambda k: records[k][1]["sse"])
    return records, winner, trace
