"""Verify every initial feature and measure safe opening decisions by article."""

import sys
from time import perf_counter

import numpy as np

from src.beacon import require
from src.beacon_panel import development
from src.halo import LIMIT, TIMES, enumerate_pairs, solve
from src.halo_grade import allocate, analyze, record
from src.rank_forecast import opening
from src.velocity_store import check_seals
from src.verdict_grade import Answers

from .common import write
from .halo_fit import HOME, extra, file_digest, forecast
from .nearby_compare import get, records
from .nearby_data import design_set
from .reader_replay import records as saved


def check(data):
    x, p, span = data
    fast = solve(*data)
    brute = solve(*data, compact=False)
    score = np.max(np.abs(fast.pair - brute.pair))
    delta = 0.0
    chosen = np.random.default_rng(95423).permutation(len(span))[:128]
    for i in chosen:
        s = x[p[i] : p[i + 1]]
        exact = np.vstack([enumerate_pairs(s, *span[i], t, LIMIT) for t in TIMES])
        delta = max(delta, np.max(np.abs(exact - fast.pair[i])))
    require(score < 1e-8 and delta < 1e-8, "Numerical disagreement")
    return dict(
        checked=len(span), tokens=len(x), max_pair=score, independent=len(chosen), max_numpy=delta
    )


def design():
    check_seals(
        "HALO-PLAN",
        "HALO-FIT-CODE",
        "HALO-FIT",
        "HALO-GRADE-CODE",
        "NEARBY-CHECK-CODE",
        "NEARBY-FIT",
    )
    require(
        {v["inventory"] for v in saved("halo_fit")} == {file_digest(HOME / "inventory.json")},
        "Wrong source",
    )
    d, _ = design_set()
    features, data = extra("check", d)
    inspected = check(data)
    x = get("field").observe(d.y, d.streams)
    f = forecast(x, features)
    purchases = {
        (k, v, z): r for k, v, z, r in allocate(x.values["source"], x.leader, opening(d.y), f)
    }
    require(len(purchases) == 72, "Missing plans")
    # Chosen cuts are fixed before the book enters the comparison.
    book = Answers.make(*development("check"))
    rows = record(purchases, x.leader, f, book)
    checked = next(
        r for r in records("accuracy") if r["view"] == "field" and r["target"] == "shortfall"
    )
    output = analyze(rows, draws=100)[0]
    require(abs(float(checked["mse"]) - output[0]["mse"]) < 1e-13, "Different earlier baseline")
    write("halo_articles", rows)
    write("halo_check", [inspected])
    print("verified", inspected, flush=True)
    time_data("questions", data, LIMIT, 5)


def time_data(name, data, cap, repeats):
    elapsed = []
    times = []
    x, p, span = data
    pair = None
    for compact in (True, False):
        t = []
        for _ in range(repeats):
            start = perf_counter()
            other = solve(*data, cap=cap, compact=compact)
            t.append(perf_counter() - start)
        elapsed.append(float(np.median(t)))
        times.append(min(t))
        if pair is None:
            pair = other.pair
        error = float(np.max(np.abs(pair - other.pair)))
        relative = float(np.max(np.abs(pair - other.pair) / np.maximum(1.0, np.abs(pair))))
    require(relative < 1e-6 and np.min(times) > 0, "Invalid scale result")
    n = np.diff(p)
    k = np.minimum(cap, n)
    pairs = int((k * (2 * n - k + 1) // 2).sum())
    overlapping = 0
    for (a, b), length in zip(span, n, strict=True):
        i = np.arange(max(0, a - cap + 1), b)
        overlapping += int(np.sum(np.minimum(i + cap, length) - np.maximum(i, a)))
    return dict(
        kind=name,
        n=len(span),
        tokens=len(x),
        cap=cap,
        times=len(TIMES),
        pairs=pairs,
        overlap=overlapping,
        repeats=repeats,
        seconds=elapsed[0],
        direct=elapsed[1],
        speed=elapsed[1] / elapsed[0],
        minimum=times[0],
        best_direct=times[1],
        error=error,
        scaled=relative,
    )


def scale():
    check_seals("HALO-PLAN", "HALO-FIT-CODE", "HALO-GRADE-CODE")
    d, _ = design_set()
    _, data = extra("check", d)
    out = [time_data("questions", data, LIMIT, 5)]
    del data, d
    rng = np.random.default_rng(149112)
    for n, cap in (
        (64, 30),
        (384, 30),
        (4096, 30),
        (16384, 30),
        (65536, 30),
        (1048576, 30),
        (65536, 128),
        (65536, 512),
    ):
        x = rng.normal(size=(n, 3)) * 3
        span = np.array([[n // 2, n // 2 + 7]])
        data = (x, np.array([0, n]), span)
        out.append(time_data("synthetic", data, cap, 1 if n * cap > 10000000 else 5))
        print(n, cap, "speed", round(out[-1]["speed"], 3), flush=True)
    write("halo_timing", out)


def replay(export=False):
    check_seals("HALO-PLAN", "HALO-FIT-CODE", "HALO-FIT", "HALO-GRADE-CODE")
    rows = saved("halo_articles")
    out = analyze(rows)
    for name, table in zip(("halo_summary", "halo_changes"), out, strict=True):
        if export:
            write(name, table)
        for a, b in zip(saved(name), table, strict=True):
            require(
                set(a) == set(b)
                and all(
                    a[k] == v if isinstance(v, str) else abs(float(a[k]) - float(v)) < 1e-11
                    for k, v in b.items()
                ),
                "Mismatch in public tables",
            )
    print("verified", len(rows), "article totals", *(len(t) for t in out))


if __name__ == "__main__":
    if sys.argv[1:] == ["export"]:
        design()
        scale()
        replay(True)
    elif not sys.argv[1:]:
        replay()
    else:
        raise ValueError("Omit arguments or use export to regenerate")
