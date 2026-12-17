"""Replay all 35 prices and resample paired titles, holding quality qualification fixed."""

import json
import sys

import numpy as np

from src.portrait import ensure
from src.velocity_store import check_seals

from .common import write
from .glide_timing import clocks
from .glimpse_timing import ROUNDS, groups, total
from .glint_live import CONTROLS, LABELS
from .glint_routes import CHOICE
from .reader_replay import compare, records

FEES = ("queries", "words", "early", "checks", "cheap", "late")
DIFF = ("winner", "model", "words", "cheap", "checks", "late")


def targets():
    d = {v["method"]: v for v in records("glint_test_summary")}
    full = {v["method"]: v for v in records("glide_test_fixed") if v["cap"] == "0"}
    prior = {v["method"]: v for v in records("glide_test_summary") if v["mode"] == "free"}
    for k, (f, t) in CONTROLS.items():
        a = (full if t == "full" else prior)[f]
        b = dict(a, cheap=a["postings"], late=0)
        if t == "full":
            ensure(f == "order" or float(a["top"]) < float(full["order"]["top"]) - 0.005)
            b.update(early=0, checks=0, quality=int(f == "order"), passes=0)
        d[k] = b
    return d


def timeline(times, books, methods, draws=10000):
    z = np.full((len(methods), len(books), ROUNDS), np.nan)
    p = {k: i for i, k in enumerate(methods)}
    q = {k: i for i, k in enumerate(books)}
    for x in times:
        z[p[x["method"]], q[x["book"]], int(x["round"])] = float(x["seconds"])
    ensure(np.isfinite(z).all() and (z > 0).all())
    rng = np.random.default_rng(20179)
    keep = rng.integers(len(books), size=(draws, len(books)))
    hist = np.eye(len(books))[keep].sum(1)
    return z.sum(1), np.array([np.median(hist @ u, axis=1) for u in z])


def prices():
    methods = targets()
    prices = records("glint_live_costs")
    work = groups(records("glint_live_answers"), "method")
    cost = groups(records("glint_live_setup"), "method")
    ensure(set(methods) == set(cost) == set(work) == set(LABELS))
    books = list(dict.fromkeys(t["book"] for t in work["full"]))
    ensure(len(books) == 15)
    bill = clocks(prices, LABELS, books)
    rounds, boot = timeline(prices, books, LABELS)
    primary = json.loads(CHOICE.read_bytes())["primary"]
    j = LABELS.index(primary)
    ensure(
        all(
            abs(np.median(t) - bill[k]["seconds"]) < 1.0e-12
            for t, k in zip(rounds, LABELS, strict=True)
        )
    )
    other = min(
        (k for k in LABELS if k != primary and int(methods[k]["quality"])),
        key=lambda k: bill[k]["seconds"],
    )
    out = []
    for i, k in enumerate(LABELS):
        row = methods[k]
        v = work[k]
        for a in (v, cost[k]):
            ensure([t["book"] for t in a] == books)
        ensure(all(total(v, t) == int(row[t]) for t in FEES))
        ensure(
            sum(total(v, t + "_error") for t in DIFF) == 0
            and max(float(t["margin"]) for t in v) < 1.0e-8
        )
        d = bill[k]
        ratio = bill["full"]["seconds"] / d["seconds"]
        q05, q95 = np.quantile(boot[i] / boot[j], [0.025, 0.975])
        relative = rounds[i] / rounds[j]
        setup = sum(float(t["seconds"]) for t in cost[k])
        out.append(
            dict(
                method=k,
                primary=int(k == primary),
                fastest_other=int(k == other),
                **{t: row[t] for t in (*FEES, "correct", "top", "fraction", "quality")},
                **d,
                setup=setup,
                arrays=total(cost[k], "arrays") if k not in CONTROLS else -1,
                speed=ratio,
                met=int(int(row["passes"]) and ratio >= 2),
                over_primary=d["seconds"] / bill[primary]["seconds"],
                low=q05,
                high=q95,
                fastest_round_ratio=relative.min(),
                slowest_round_ratio=relative.max(),
                won=int((relative > 1.0).sum()),
            )
        )
    return out


if __name__ == "__main__":
    ensure(sys.argv[1:] in ([], ["export"]))
    check_seals(
        "GLINT-LIVE",
        "GLINT-TEST",
        "GLINT-CHOICE",
        "GLINT-CLOCK-CODE",
        "GLINT-DRIVER",
        "GLIDE-TEST",
        "GLIDE-CLOCK-SCRIPT",
        "GLIMPSE-TIMING",
    )
    y = prices()
    if sys.argv[1:]:
        write("glint_live_clock", y)
    print("verified", compare(records("glint_live_clock"), y))
