"""Reproduce the two-requirement chapter test from public scores and costs only."""

import csv
import gzip
import json
import sys
from itertools import product

import numpy as np

from src.beacon_stats import draws
from src.data import RESULTS
from src.distinction import PREVIOUS, choose
from src.portrait import CAPS, ensure
from src.velocity_store import check_seals

from .common import write
from .distinction_write import PLAN, configuration
from .reader_replay import compare, records

KEYS = (
    "top",
    "rougeL",
    "lexical",
    "reciprocal",
    "cosine",
    "margin",
    "rr",
    "words",
    "units",
    "runs",
    "common",
    "dropped",
)
SCORE = KEYS[:7]
PRIMARY = dict(top=0.04, rougeL=-0.005)


def read(path):
    with gzip.open(RESULTS / (path + ".csv.gz"), "rt") as s:
        yield from csv.DictReader(s)


def index(r):
    return r["book"], r["method"], int(r["slot"]), int(r["branch"])


def load(part):
    config = configuration(part)
    names = (*PREVIOUS, *config)
    prefix = "distinction_" + part + "_"
    source = records(prefix + "cost")
    earlier = {
        index(r): r
        for r in read("emphasis_chapters")
        if r["split"] == part and r["method"] in PREVIOUS
    }
    fees = {
        (v["book"], v["method"], int(v["slot"]), int(v["chapter"])): v
        for v in read(prefix + "contract")
    }
    stream = iter(read(prefix + "grades"))
    blocks = []
    checks = []
    logs = []
    for item in source:
        bid, n = item["book"], int(item["chapters"])
        scores = np.empty((n, len(names), 3, len(KEYS)))
        counts = np.zeros(n, int)
        for k, s, i in product(range(len(names)), range(3), range(n)):
            r = next(stream)
            field = (bid, names[k], s, i + 1)
            ensure(r["split"] == part and index(r) == field and int(r["n"]) == n)
            t = fees.pop(field)
            ensure(
                t["split"] == part
                and int(t["lexical"]) == int(r["units"])
                and all(t[x] == r[x] for x in ("words", "runs", "dropped", "common"))
            )
            ensure(
                0 <= int(r["common"]) <= int(r["words"]) <= CAPS[s]
                and 0 <= int(r["runs"]) <= int(r["words"])
            )
            if int(r["dropped"]):
                ensure(s > 0 and config[names[k]].restart)
            ensure(counts[i] in (0, int(r["references"])) and int(r["references"]) >= 1)
            counts[i] = int(r["references"])
            scores[i, k, s] = [float(r[x]) for x in KEYS]
            if names[k] in PREVIOUS:
                old = earlier.pop(field)
                diff = {x: abs(float(old[x]) - float(r[x])) for x in (*SCORE, "words", "runs")}
                ensure(
                    diff["rougeL"] < 1e-12
                    and max(diff[x] for x in ("words", "runs", "lexical", "rr")) < 1e-12
                )
                checks.append((names[k], diff))
        ensure(
            np.isfinite(scores).all()
            and (scores[:, :, :, :4] >= 0).all()
            and (scores[:, :, :, :4] <= 1 + 1e-10).all()
        )
        blocks.append(scores)
        for j, name in enumerate(names):
            for k, cap in enumerate(CAPS):
                d = scores[:, j, k].mean(0)
                logs.append(
                    dict(
                        split=part,
                        book=bid,
                        method=name,
                        slot=k,
                        cap=cap,
                        chapters=n,
                        references=int(counts.sum()),
                        **dict(zip(KEYS, d, strict=True)),
                    )
                )
    ensure(not earlier and not fees and next(stream, None) is None)
    tests = []
    for name in PREVIOUS:
        for k in (*SCORE, "words", "runs"):
            v = np.array([r[k] for tag, r in checks if name == tag])
            tests.append(
                dict(
                    split=part,
                    method=name,
                    measure=k,
                    n=len(v),
                    maximum=v.max(),
                    changed=int((v > 0).sum()),
                )
            )
    meta = dict(
        split=part,
        books=len(source),
        chapters=sum(len(x) for x in blocks),
        references=sum(
            x["references"] for x in logs if x["method"] == "specialist" and x["slot"] == 0
        ),
    )
    ensure(
        (meta["books"], meta["chapters"], meta["references"])
        == ((19, 511, 1312) if part == "val" else (15, 467, 949))
    )
    return names, blocks, logs, tests, meta


def intervals(a):
    low, high = np.quantile(a[1:], [0.025, 0.975])
    return dict(delta=a[0], low=low, high=high)


def summarize(names, blocks, meta, which, draw_count=10000):
    chapters = np.concatenate(blocks)
    books = np.stack([x.mean(0) for x in blocks])
    average = books.mean(0)
    if which is None:
        main, control = choose(
            {
                k: dict(zip(KEYS, v, strict=True))
                for k, v in zip(names, average.mean(1), strict=True)
            }
        )
    else:
        main, control = which
    settings = dict(main=main, control=control)
    k = names.index(main)
    target = names.index("specialist")
    bootstrap = draws([len(books)], n=draw_count, seed=919381) / len(books)
    by_level = []
    changes = []
    contrasts = []
    goals = []
    reps = (bootstrap @ books.reshape(len(books), -1)).reshape(len(bootstrap), *books.shape[1:])
    for s in (-1, 0, 1, 2):
        values = reps.mean(axis=2) if s == -1 else reps[:, :, s]
        for j, name in enumerate(names):
            by_level.append(
                dict(**meta, slot=s, method=name, **dict(zip(KEYS, values[0, j], strict=True)))
            )
            if j == k:
                continue
            d = values[:, k] - values[:, j]
            for f, m in enumerate(KEYS):
                contrasts.append(
                    dict(**meta, slot=s, method=main, other=name, measure=m, **intervals(d[:, f]))
                )
        gates = {}
        for metric, threshold in PRIMARY.items():
            f = KEYS.index(metric)
            gain = values[:, k, f] - values[:, target, f]
            gates[metric + "_margin"] = gain[0] - threshold
            gates[metric + "_lower"] = np.quantile(gain[1:], 0.025) - threshold
        goals.append(
            dict(
                **meta,
                slot=s,
                method=main,
                **gates,
                observed=int(all(gates[m + "_margin"] >= 0 for m in PRIMARY)),
                lower=int(all(v >= 0 for v in gates.values())),
            )
        )
    for j, name in enumerate(names):
        for f, metric in enumerate(KEYS[:3]):
            for a, b in ((0, 1), (1, 2), (0, 2)):
                v = chapters[:, j, b, f] - chapters[:, j, a, f]
                d = reps[:, j, b, f] - reps[:, j, a, f]
                changes.append(
                    dict(
                        **meta,
                        method=name,
                        measure=metric,
                        early=a,
                        late=b,
                        better=int((v > 0).sum()),
                        same=int((v == 0).sum()),
                        worse=int((v < 0).sum()),
                        **intervals(d),
                    )
                )
    return settings, dict(summary=by_level, contrasts=contrasts, goals=goals, changes=changes)


def main(part, export):
    check_seals(
        "DISTINCTION-PLAN",
        "DISTINCTION-MENU",
        "DISTINCTION-WRITER",
        "DISTINCTION-JUDGE",
        "DISTINCTION-ANALYSIS",
        "DISTINCTION-" + part.upper() + "-GRADES",
        "DISTINCTION-" + part.upper() + "-POSITIONS",
        "EMPHASIS-GRADES",
    )
    names, blocks, books, audit, meta = load(part)
    selection = None if part == "val" else json.loads(PLAN.read_bytes())
    pair = None if selection is None else (selection["main"], selection["control"])
    settings, out = summarize(names, blocks, meta, pair)
    print(part, settings, flush=True)
    if export and part == "val":
        ensure(not PLAN.exists() or json.loads(PLAN.read_bytes()) == settings)
        PLAN.write_text(json.dumps(settings, indent=2) + "\n")
    ensure(settings == json.loads(PLAN.read_bytes()))
    for suffix, data in dict(books=books, audit=audit, **out).items():
        name = "distinction_" + part + "_" + suffix
        if export:
            write(name, data)
        print(name, compare(records(name), data), flush=True)


if __name__ == "__main__":
    ensure(sys.argv[1:] in (["val"], ["test"], ["val", "export"], ["test", "export"]))
    main(sys.argv[1], len(sys.argv) == 3)
