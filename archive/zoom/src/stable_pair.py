"""Summarize within-process comparisons by enumerating the paired session resamples."""

from itertools import product

import numpy as np


def ensure(ok):
    if not ok:
        raise ValueError("Invalid paired timing archive")


def samples(k):
    """Two independent draws in each original stratum of size two."""
    ensure(type(k) is int and 1 <= k <= 9)
    first = np.array(list(product(range(3), repeat=k)))
    weights = np.stack((first, 2 - first), axis=2).reshape(len(first), -1)
    mult = 2 ** (first == 1).sum(axis=1)
    ensure(np.all(weights.sum(axis=1) == 2 * k) and mult.sum() == 4**k)
    return weights, mult


def percentile(x, mult, q):
    """Linear interpolation over the conceptual expanded list with integral multiplicities."""
    ensure(len(x) == len(mult) > 0 and 0 <= q <= 1 and np.all(mult > 0))
    order = np.argsort(x)
    depths = np.cumsum(mult[order])
    rank = (depths[-1] - 1) * q
    a, b = np.searchsorted(depths, [int(rank), int(np.ceil(rank))], side="right")
    return x[order[a]] + (rank - int(rank)) * (x[order[b]] - x[order[a]])


def profile(base, test, weights, mult):
    ensure(
        base.shape == test.shape == (weights.shape[1],)
        and len(weights) == len(mult)
        and np.isfinite(base).all()
        and np.isfinite(test).all()
        and min(base) > 0
        and min(test) > 0
    )
    left, right = weights @ base, weights @ test
    jack = (base.sum() - base) / (test.sum() - test)
    ratios = left / right
    return dict(
        sessions=len(base),
        draw_count=int(mult.sum()),
        groups=len(mult),
        baseline=base.sum(),
        tested=test.sum(),
        wins=int((base > test).sum()),
        ratio=base.sum() / test.sum(),
        saved=base.sum() - test.sum(),
        lo=percentile(ratios, mult, 0.025),
        hi=percentile(ratios, mult, 0.975),
        saved_lo=percentile(left - right, mult, 0.025),
        saved_hi=percentile(left - right, mult, 0.975),
        jack_lo=jack.min(),
        jack_hi=jack.max(),
        median_ratio=np.median(base / test),
    )


def timings(session_rows, rows, totals, trial):
    primary = {"live": "planned", "online": "online"}[trial]
    names = {
        "live": ("planned", "existing", "uniform", "flexible"),
        "online": ("online", "existing", "uniform", "fresh"),
    }[trial]
    roster = [r["role"] for r in session_rows]
    ensure(
        [int(r["session"]) for r in session_rows] == list(range(18))
        and roster == ["progress"] * 6 + (["brief"] * 2 + ["original"] * 2) * 3
    )
    ensure(len(rows) == 288 and len(totals) == 16)
    table = {}
    for v in rows:
        i = int(v["session"])
        key = (v["method"], i, int(v["level"]))
        ensure(
            key not in table
            and v["method"] in names
            and 0 <= i < 18
            and 0 <= key[-1] < 4
            and roster[i] == v["role"]
        )
        table[key] = v
    for v in totals:
        z = [r for r in rows if r["method"] == v["method"] and v["role"] in ("all", r["role"])]
        ensure(len(z) == int(v["n"]) > 0)
        for k in ("key", "value", "elements", "vocab", "logits", "changed", "words", "discrepancy"):
            ensure(sum(int(r[k]) for r in z) == int(v[k]))
        for tag in ("fresh_", "reuse_") if trial == "live" else ("",):
            for k in ("generated", "tokens", "blocks"):
                ensure(sum(int(r[tag + k]) for r in z) == int(v[tag + k]))
            for k in ("first", "seconds"):
                elapsed = sum(float(r[tag + k]) + float(r[tag + "planner"]) for r in z)
                ensure(abs(elapsed - float(v[tag + k])) < 1e-8)
    weights, mult = samples(9)
    for field in ("first", "seconds"):
        fees = {}
        for service in names:
            for tag in ("fresh_", "reuse_") if trial == "live" else ("",):
                label = "fresh_" + service if tag == "fresh_" else service
                cost = []
                for i in range(18):
                    sel = [table[service, i, j] for j in range(4)]
                    cost.append(sum(float(r[tag + field]) + float(r[tag + "planner"]) for r in sel))
                fees[label] = np.array(cost)
        for name, cost in fees.items():
            if name != primary:
                yield dict(
                    trial=trial,
                    measure=field,
                    service=primary,
                    control=name,
                    **profile(cost, fees[primary], weights, mult),
                )
