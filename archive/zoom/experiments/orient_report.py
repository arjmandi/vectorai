"""Verify the sealed variable-setting trial from chapter numbers and scores only."""

import csv
import gzip
import sys
from collections import defaultdict
from itertools import product

import numpy as np

from src.beacon_stats import draws
from src.data import RESULTS
from src.orient import DIM, RANK
from src.orient_compare import MODELS
from src.portrait import ensure
from src.velocity_store import check_seals

from .common import write
from .orient_build import KINDS
from .orient_read import POINTS, REPEATS, TIMED, request
from .reader_replay import compare, records

DRAWS = 10000


def load(name):
    with gzip.open(RESULTS / (name + ".csv.gz"), "rt") as s:
        yield from csv.DictReader(s)


def by(a, k):
    blocks = defaultdict(list)
    for x in a:
        blocks[x[k]].append(x)
    return blocks


def key(v):
    return v["book"], int(v["chapter"]), int(v["reference"])


def interval(v):
    lo, hi = np.quantile(v[1:], [0.025, 0.975])
    return dict(mean=v[0], low=lo, high=hi)


def ratios(weights, values, denom):
    return (weights @ np.array(values)) / (weights @ np.array(denom))


def mean(v, k):
    return np.mean([float(r[k]) for r in v])


def total(v, k):
    return sum(int(r[k]) for r in v)


def macro(part, k):
    return np.mean([mean(a, k) for a in by(part, "chapter").values()])


def maximum(v, k):
    return max(float(t[k]) for t in v)


def validate(part, v, info, n):
    ensure(len(v) == int(info["requests"]) and len({key(r) for r in v}) == len(v) > 0)
    units = by(v, "chapter")
    ensure(set(map(int, units)) == set(range(1, n + 1)))
    for a in units.values():
        ensure(sorted(int(r["reference"]) for r in a) == list(range(1, len(a) + 1)))
    for r in v:
        j, i, k = key(r)
        ensure(r["split"] == part and r["book"] == info["book"] and int(r["n"]) == n)
        ensure(float(r["setting"]) == request(part, j, i - 1, k - 1))
        ensure(
            0 <= float(r["top"]) <= 1
            and 0 <= float(r["full"]) <= 1
            and int(r["false"]) == 0
            and 1 <= int(r["remaining"]) <= n
            and 1 <= int(r["choice"]) <= n
            and 1 <= int(r["answer"]) <= n
        )
        ensure(int(r["agreement"]) == int(r["answer"] == r["choice"]))
        if int(r["certified"]):
            ensure(r["choice"] == r["answer"] and int(r["extra"]) == 0 and int(r["remaining"]) == 1)
        else:
            ensure(int(r["extra"]) > 0)
        ensure(1 <= int(r["depth"]) <= 12 and n <= int(r["reads"]) <= n * int(r["depth"]))
    ensure(maximum(v, "excess") < 1e-12 and maximum(v, "native") < 1e-8)


def compare_methods(part, info, records0, answers, weights):
    items = {v["book"]: v for v in info}
    n = {bid: int(records0[bid, "adaptive"]["n"]) for bid in items}
    counts = np.array([int(t["requests"]) for t in info])
    budget = np.array([RANK * x * y for x, y in zip(n.values(), counts, strict=True)])
    baseline = {key(r): r for r in answers["adaptive"]}
    all_methods = []
    verify = []
    book = []
    bins = []
    for name in MODELS:
        data = answers[name]
        grouped = by(data, "book")
        ensure(set(grouped) == set(items))
        for r in data:
            ref = baseline[key(r)]
            ensure(all(r[f] == ref[f] for f in ("answer", "full", "cosine", "full_rr", "setting")))
        for bid, values in grouped.items():
            validate(part, values, items[bid], n[bid])
            book.append(
                dict(
                    split=part,
                    book=bid,
                    method=name,
                    requests=len(values),
                    n=n[bid],
                    resolved=total(values, "certified"),
                    agreement=total(values, "agreement"),
                    reads=total(values, "reads"),
                    extra=total(values, "extra"),
                    full=macro(values, "full"),
                    top=macro(values, "top"),
                    rr=macro(values, "full_rr"),
                    largest=maximum(values, "error"),
                    max_width=maximum(values, "width"),
                    smallest=int(min(int(v["reads"]) for v in values)),
                    largest_reads=int(maximum(values, "reads")),
                )
            )
        panel = {r["book"]: r for r in book if r["method"] == name}

        def outcome(k, panel=panel):
            return np.array([panel[bid][k] for bid in items])

        top = weights @ outcome("top") / len(panel)
        full = weights @ outcome("full") / len(panel)
        observed = ratios(weights, outcome("resolved"), counts)
        aligned = ratios(weights, outcome("agreement"), counts)
        bill = ratios(weights, outcome("reads"), budget)
        proxies = [records0[bid, ("adaptive" if name == "fixed" else name)] for bid in items]
        all_methods.append(
            dict(
                split=part,
                method=name,
                n=len(data),
                chapters=sum(n.values()),
                certified=int(outcome("resolved").sum()),
                agreement=int(outcome("agreement").sum()),
                reads=int(outcome("reads").sum()),
                fraction=bill[0],
                full=full[0],
                top=top[0],
                extra=int(outcome("extra").sum()),
                maximum=maximum(data, "error"),
                median=float(np.median([float(x["error"]) for x in data])),
                native=maximum(data, "native"),
                false=total(data, "false"),
                excess=maximum(data, "excess"),
                bytes=total(proxies, "bytes"),
                source=total(proxies, "source_bytes"),
                compile=sum(float(t["compile"]) + float(t["save"]) for t in proxies),
                reopen=sum(float(t["reopen"]) for t in proxies),
            )
        )
        for k, value in dict(
            rate=observed, agreement=aligned, cost=bill, full=full, top=top, change=top - full
        ).items():
            verify.append(dict(split=part, method=name, measure=k, **interval(value)))
        for k, v in sorted(by(data, "depth").items(), key=lambda x: int(x[0])):
            bins.append(
                dict(
                    split=part,
                    method=name,
                    depth=int(k),
                    requests=len(v),
                    certified=total(v, "certified"),
                    reads=total(v, "reads"),
                    extra=total(v, "extra"),
                )
            )
    a = all_methods[0]
    ensure(
        a["method"] == "adaptive"
        and a["bytes"] == 21992 * a["chapters"]
        and all(
            r["bytes"] <= a["chapters"] * DIM * 8 * 8
            for r in all_methods
            if r["method"] not in ("raw8", "extended")
        )
    )
    return dict(summary=all_methods, limits=verify, books=book, depth=bins)


def profiles(part, points, primary, books, weights):
    check = {(key(t), float(t["setting"])): t for t in points}
    expect = set(product(map(key, primary), POINTS))
    ensure(len(check) == len(points) and set(check) == expect)
    rows = []
    for axis, t in enumerate(POINTS):
        group = [check[key(r), t] for r in primary]
        initial = [check[key(r), 0.0] for r in primary]
        last = [check[key(r), POINTS[max(0, axis - 1)]] for r in primary]
        for tab in (group, initial, last):
            ensure(all(r["split"] == part for r in tab))

        def values(table, name):
            bybook = by(table, "book")
            return weights @ np.array([macro(bybook[b], name) for b in books]) / len(books)

        current = values(group, "top")
        equal = values(initial, "top")
        before = values(last, "top")
        step = np.array(
            [float(x["top"]) - float(y["top"]) for x, y in zip(group, last, strict=True)]
        )
        change = interval(current - equal)
        delta = interval(current - before)
        rows.append(
            dict(
                split=part,
                t=t,
                n=len(group),
                top=current[0],
                rr=values(group, "rr")[0],
                cosine=values(group, "cosine")[0],
                gain=change["mean"],
                low=change["low"],
                high=change["high"],
                step=delta["mean"],
                step_low=delta["low"],
                step_high=delta["high"],
                changed=sum(
                    x["address"] != y["address"] for x, y in zip(group, initial, strict=True)
                ),
                better=int((step > 0).sum()),
                worse=int((step < 0).sum()),
            )
        )
    return rows


def frontier(part, data, primary):
    example = {key(r): r for r in primary}
    groups = by(data, "depth")
    ensure(set(map(int, groups)) == set(range(1, RANK + 1)))
    previous = {}
    rows = []
    for d in range(1, RANK + 1):
        block = groups[str(d)]
        ensure(len(block) == len(example) and set(map(key, block)) == set(example))
        for v in block:
            origin = example[key(v)]
            ensure(
                v["split"] == part
                and int(v["fixed_reads"]) == d * int(origin["n"])
                and int(v["active_reads"]) <= d * int(origin["n"])
                and int(v["certified"]) == int(int(v["remaining"]) == 1)
            )
            if d > 1:
                last = previous[key(v)]
                delta = 0 if int(last["certified"]) else int(last["remaining"])
                ensure(
                    int(last["remaining"]) >= int(v["remaining"])
                    and int(last["active_reads"]) + delta == int(v["active_reads"])
                )
            if d == RANK:
                ensure(
                    v["active_reads"] == origin["reads"]
                    and v["same"] == origin["agreement"]
                    and v["certified"] == origin["certified"]
                )
        previous = {key(x): x for x in block}
        rows.append(
            dict(
                split=part,
                depth=d,
                n=len(block),
                certified=total(block, "certified"),
                agreement=total(block, "same"),
                fixed=total(block, "fixed_reads"),
                active=total(block, "active_reads"),
            )
        )
    return rows


def clock_summary(split, stamps, meta):
    rows = []
    allkeys = set(product(range(REPEATS), [t["book"] for t in meta], TIMED))
    for r in stamps:
        item = int(r["round"]), r["book"], r["method"]
        ensure(r["split"] == split and item in allkeys and float(r["seconds"]) > 0)
        allkeys.remove(item)
    ensure(not allkeys)
    encoding = sum(float(t["seconds"]) for t in meta)
    setup = sum(float(t["setup"]) for t in meta)
    for name in TIMED:
        observed = np.array(
            [
                sum(
                    float(t["seconds"])
                    for t in stamps
                    if t["method"] == name and int(t["round"]) == k
                )
                for k in range(REPEATS)
            ]
        )
        rows.append(
            dict(
                split=split,
                method=name,
                n=total(meta, "requests"),
                rounds=REPEATS,
                setup=setup,
                encode=encoding,
                minimum=observed.min(),
                median=np.median(observed),
                maximum=observed.max(),
            )
        )
    return rows


def run(part, export):
    check_seals(
        "ORIENT-PLAN",
        "ORIENT-EQUATION",
        "ORIENT-BUILD",
        "ORIENT-READER",
        "ORIENT-ANALYSIS",
        "ORIENT-" + part.upper() + "-RECORDS",
        "ORIENT-" + part.upper() + "-REQUESTS",
    )
    prefix = "orient_" + part + "_"
    meta = records(prefix + "questions")
    bids = [r["book"] for r in meta]
    check = {(r["book"], r["kind"]): r for r in records(prefix + "records")}
    ensure(set(check) == set(product(bids, KINDS)))
    obs = by(load(prefix + "answers"), "method")
    ensure(set(obs) == set(MODELS))
    primary = obs["adaptive"]
    ensure((len(meta), len(primary)) == ((19, 1312) if part == "val" else (15, 949)))
    weights = draws([len(meta)], n=DRAWS, seed=71387)
    result = compare_methods(part, meta, check, obs, weights)
    result["settings"] = profiles(part, list(load(prefix + "profiles")), primary, bids, weights)
    result["frontier"] = frontier(part, list(load(prefix + "prefix")), primary)
    result["clock"] = clock_summary(part, records(prefix + "times"), meta)
    for name, data in result.items():
        if export:
            write(prefix + name, data)
        print(name, compare(records(prefix + name), data), flush=True)


if __name__ == "__main__":
    ensure(sys.argv[1:] in (["val"], ["test"], ["val", "export"], ["test", "export"]))
    run(sys.argv[1], len(sys.argv) == 3)
