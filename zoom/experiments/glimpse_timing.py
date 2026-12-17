"""Replay the service clock, validation route and price of optional and forced exits."""

import csv
import gzip
import json
import sys
from collections import defaultdict
from statistics import median

import numpy as np

from src.data import RESULTS
from src.glimpse_live import WORK
from src.glimpse_policy import Panel, interval
from src.glimpse_read import CAPS, SELECTORS
from src.portrait import ensure
from src.velocity_store import check_seals

from .common import write
from .glimpse_live import ROUNDS
from .glimpse_score import SELECT
from .reader_replay import compare, records


def groups(rows, key):
    result = defaultdict(list)
    for x in rows:
        result[x[key]].append(x)
    return result


def total(rows, k):
    return sum(int(v[k]) for v in rows)


def times(rows):
    a = groups(rows, "round")
    ensure(len(a) == ROUNDS)
    costs = []
    for v in a.values():
        ensure(len({x["book"] for x in v}) == len(v) > 0)
        costs.append(sum(float(x["seconds"]) for x in v))
    ensure(min(costs) > 0.0)
    return dict(seconds=median(costs), minimum=min(costs), maximum=max(costs))


def clock_table(split, choice):
    measurements = records("glimpse_live_times")
    grouped = groups(measurements, "method")
    verify = groups(records("glimpse_live_checks"), "method")
    setup = groups(records("glimpse_live_setup"), "method")
    arithmetic = records("glimpse_live_arithmetic")
    fixed = records("glimpse_test_fixed")
    active = records("glimpse_test_adaptive")
    check = records("glimpse_test_conditions")
    ensure(split == "test" and len(grouped) == len(SELECTORS) * 3 + 2)
    books = {x["book"] for x in arithmetic}
    ensure(len(books) == len(arithmetic) == 15)
    for stage, v in groups(measurements, "task").items():
        n = 2 if stage == "arithmetic" else 24
        ensure(stage in ("arithmetic", "service") and len(v) == n * ROUNDS * len(books))
        for block in groups(v, "book").values():
            for r in groups(block, "round").values():
                ensure(
                    len({x["method"] for x in r}) == n
                    and sorted(int(x["slot"]) for x in r) == list(range(n))
                )
    full = times(grouped[choice["full"] + "_full"])["seconds"]
    data = []
    for f in SELECTORS:
        opened = setup[f]
        ensure(len({x["parameters"] for x in opened}) == 1 and len(opened) == len(books))
        for task in WORK:
            k = f + "_" + task
            price = times(grouped[k])
            actual = verify[k]
            ensure(len(actual) == 15 and {x["book"] for x in actual} == books)
            if task == "adaptive":
                item = next(v for v in active if v["method"] == f)
            else:
                item = next(
                    v
                    for v in fixed
                    if v["method"] == f and int(v["cap"]) == (24 if task == "short" else 0)
                )
            size = int(item["queries"])
            errors = {col: total(actual, col) for col in ("wrong", "level", "cost", "visits")}
            ensure(
                total(actual, "queries") == size
                and total(actual, "words") == int(item["words"])
                and total(actual, "postings") == int(item["postings"])
            )
            enough = next(
                int(r["passes"]) for r in check if r["method"] == f and r["comparator"] == "chosen"
            )
            data.append(
                dict(
                    method=f,
                    task=task,
                    queries=size,
                    words=item["words"],
                    fraction=item["fraction"],
                    top=item["top"],
                    **errors,
                    gap_error=max(float(r["error"]) for r in actual),
                    **price,
                    us=price["seconds"] / size * 1.0e6,
                    reference=choice["full"],
                    speed=full / price["seconds"],
                    own=times(grouped[f + "_full"])["seconds"] / price["seconds"],
                    passed=int(
                        task == "adaptive"
                        and sum(errors.values()) == 0
                        and enough
                        and full >= 2 * price["seconds"]
                    ),
                    index=total(opened, "index"),
                    parameters=opened[0]["parameters"],
                    archive=total(opened, "bytes"),
                    create=sum(float(r["create"]) for r in opened),
                    reopen=sum(float(r["reopen"]) for r in opened),
                )
            )
    c = times(grouped["pairs"])
    s = times(grouped["stream"])
    comparison = dict(
        queries=total(arithmetic, "queries"),
        postings=total(arithmetic, "postings"),
        unique=total(arithmetic, "unique"),
        pairs=total(arithmetic, "pairs"),
        changed=total(arithmetic, "changed"),
        features=max(float(x["feature"]) for x in arithmetic),
        scores=max(float(x["score"]) for x in arithmetic),
        **{"pairs_" + k: v for k, v in c.items()},
        **{"stream_" + k: v for k, v in s.items()},
        speed=c["seconds"] / s["seconds"],
    )
    return data, [comparison]


def cause(split, choice):
    with gzip.open(RESULTS / f"glimpse_{split}_scores.csv.gz", "rt") as s:
        p = Panel.load(csv.DictReader(s))
    q = np.arange(p.q)
    for method in SELECTORS:
        tag = choice["models"].get(method, method)
        d = p.by[tag]
        stop = p.locate(tag, **choice["stops"][method])
        sel = q, stop
        ended = d["terminal"][sel].astype(bool)
        legit = d["top"][sel]
        full = d["top"][:, -1]
        for j, k in enumerate(CAPS):
            for flag in (0, 1):
                subset = (stop == j) & (ended == flag)
                if not subset.any():
                    continue
                delta = (legit - full) * subset
                stats = interval(p, p.weights @ delta, np.zeros(p.books))
                yield dict(
                    split=split,
                    method=method,
                    limit=k,
                    terminal=flag,
                    queries=int(subset.sum()),
                    lost_queries=int((delta < 0.0).sum()),
                    won_queries=int((delta > 0.0).sum()),
                    words=int(d["words"][sel][subset].sum()),
                    saved=int((d["words"][subset, -1] - d["words"][sel][subset]).sum()),
                    **stats,
                )


def run(export):
    check_seals(
        "GLIMPSE-CHOICE",
        "GLIMPSE-LIVE",
        "GLIMPSE-LIVE-PLAN",
        "GLIMPSE-TIMING",
        "GLIMPSE-TEST-SCORES",
        "GLIMPSE-VAL-SCORES",
        "GLIMPSE-TEST-REPORT",
    )
    choice = json.loads(SELECT.read_bytes())
    data, a = clock_table("test", choice)
    rows = dict(
        clock=data, numeric=a, ends=[row for s in ("val", "test") for row in cause(s, choice)]
    )
    for k, v in rows.items():
        key = "glimpse_live_" + k
        if export:
            write(key, v)
        print(key, compare(records(key), v), flush=True)


if __name__ == "__main__":
    ensure(sys.argv[1:] in ([], ["export"]))
    run(bool(sys.argv[1:]))
