"""Replay both validation choices and the two different tests of a winning address."""

import csv
import gzip
import json
import sys
from collections import defaultdict
from statistics import median

import numpy as np

from src.bend import SIZE
from src.cone import price
from src.data import RESULTS
from src.portrait import ensure
from src.velocity_store import check_seals

from .common import write
from .cone_read import ORIGINAL, REPEATS, SELECT, variants
from .reader_replay import compare, records


def grouped(rows, keys):
    out = defaultdict(list)
    for x in rows:
        out[tuple(x[k] for k in keys.split())].append(x)
    return out


def total(rows, k):
    return sum(int(x[k]) for x in rows)


def peak(rows, k):
    return max(float(x[k]) for x in rows)


def amount(rows, k):
    return sum(float(x[k]) for x in rows)


def choices(summary):
    eligible = [x for x in summary if x["candidate"] and x["eligible"]]
    ensure(eligible)

    def key(x, order):
        return (-x["proof"], *[x[v] for v in order], x["bytes"], x["method"])

    return dict(
        time=min(eligible, key=lambda x: key(x, ["batch", "reads"]))["method"],
        projections=min(eligible, key=lambda x: key(x, ["reads", "batch"]))["method"],
    )


def estimates(times, books, methods):
    by = grouped(times, "task round book")
    ensure(len(by) == len(books) * 2 * REPEATS)
    for (task, turn, bid), xs in by.items():
        ensure(task in ("first", "batch") and 0 <= int(turn) < REPEATS and bid in books)
        ensure(
            sorted(int(x["slot"]) for x in xs) == list(range(len(methods)))
            and {x["method"] for x in xs} == methods
        )
        ensure(
            all(
                int(x["requests"]) == (1 if task == "first" else books[bid])
                and float(x["seconds"]) > 0.0
                for x in xs
            )
        )
    blocks = grouped(times, "method task round")
    return {
        (name, task): np.array(
            [amount(blocks[name, task, str(i)], "seconds") for i in range(REPEATS)]
        )
        for task in ("first", "batch")
        for name in methods
    }


def decision(x):
    return x["eligible"] and x["proof"] == x["queries"] and x["agree"] == x["queries"]


def comparisons(summary, rounds, target):
    direct = min(
        (v for v in summary if v["method"] in ("matrix", "compiled")), key=lambda v: v["batch"]
    )
    bend = next(v for v in summary if v["method"] == "bend")
    for x in summary:
        if not x["candidate"]:
            continue
        name = x["method"]
        base = direct["method"]
        price = x["batch"] / direct["batch"]
        speed = bend["batch"] / x["batch"]
        safe = int(decision(x))
        yield dict(
            split=x["split"],
            method=name,
            primary=int(name == target["time"]),
            minimum=int(name == target["projections"]),
            safe=safe,
            baseline=base,
            ratio=price,
            speed=speed,
            meets=int(safe and price <= 2.0 and speed >= 2.0),
            faster=int(safe and price < 1.0 and speed > 1.0),
            paired_slow=int((rounds[name, "batch"] > 2 * rounds[base, "batch"]).sum()),
            paired_win=int((rounds[name, "batch"] < rounds[base, "batch"]).sum()),
            paired_bend=int((rounds[name, "batch"] * 2 <= rounds["bend", "batch"]).sum()),
            single_ratio=x["first"]
            / min(r["first"] for r in summary if r["method"] in ("matrix", "compiled")),
            single_speed=bend["first"] / x["first"],
            projection_ratio=x["reads"] / direct["reads"],
            bend_projection_ratio=x["reads"] / bend["reads"],
        )


def main_table(split, designs, points, build, times):
    methods = set(ORIGINAL) | set(designs)
    books = grouped(points, "method book")
    sizes = {bid: len(rows) for (method, bid), rows in books.items() if method == "bend"}
    ensure(len(sizes) == (19 if split == "val" else 15))
    labels = grouped(points, "method")
    expected = 1312 if split == "val" else 949
    ensure(sum(sizes.values()) == expected and set(labels) == {(k,) for k in methods})
    base = [
        tuple(x[k] for k in ("book", "chapter", "reference", "setting", "n", "oracle"))
        for x in labels["bend",]
    ]
    ensure(len(set(base)) == expected)
    runs = estimates(times, sizes, methods)
    by = grouped(build, "method")
    ensure(set(by) == {(k,) for k in designs} and len(build) == len(sizes) * len(designs))
    tables = []
    for name in (*ORIGINAL, *designs):
        v = labels[name,]
        ensure(
            [
                tuple(x[k] for k in ("book", "chapter", "reference", "setting", "n", "oracle"))
                for x in v
            ]
            == base
        )
        for t in v:
            w, h, k, j, d, g = [
                int(t[f]) for f in ("winner", "oracle", "agree", "correct", "proof", "left")
            ]
            ensure(
                0 <= w <= int(t["n"])
                and 1 <= h <= int(t["n"])
                and k == (w == h)
                and j == (w == int(t["chapter"]))
                and d == (g == 1)
            )
            ensure(w > 0 if name in ("compiled", "matrix") else (w > 0) == d)
            if name in designs:
                x = int(t["initial"])
                ensure(
                    1 <= g <= x <= int(t["n"])
                    and int(t["reads"]) == designs[name][0] * int(t["n"]) + 8 * x * (x > 1)
                )
                ensure(
                    0 <= float(t["rounding"]) <= float(t["paid"])
                    and 0 <= float(t["after"]) <= float(t["width"]) + 1e-12 <= 2.00001
                )
        brief = name in designs
        size = price(*designs[name]) if brief else SIZE
        f = by[name,]
        if brief:
            ensure({x["book"] for x in f} == set(sizes))
            ensure(
                all(
                    int(x["bytes"]) == int(x["n"]) * size
                    and (int(x["k"]), int(x["p"])) == designs[name]
                    for x in f
                )
            )
        a = runs[name, "batch"]
        b = runs[name, "first"]
        late = [int(x["proof"]) and not int(x["agree"]) for x in v]
        first = total(v, "first_loss")
        last = total(v, "final_loss")
        violation = peak(v, "excess")
        ok = (
            brief
            and size <= SIZE
            and violation < 1e-12
            and sum(late) == 0
            and first == 0
            and last == 0
        )
        tables.append(
            dict(
                split=split,
                method=name,
                candidate=int(brief),
                eligible=int(ok),
                bytes=size,
                queries=len(v),
                cells=total(v, "n"),
                reads=total(v, "reads"),
                agree=total(v, "agree"),
                correct=total(v, "correct"),
                proof=total(v, "proof"),
                false=sum(late),
                unresolved=sum(int(x["winner"]) == 0 for x in v),
                refined=sum(int(x["initial"]) > 1 for x in v),
                first_loss=first,
                final_loss=last,
                excess=violation,
                rounding=peak(v, "rounding"),
                width=amount(v, "width") / len(v),
                after=amount(v, "after") / len(v),
                compile=amount(f, "compile"),
                save=amount(f, "save"),
                reopen=amount(f, "reopen"),
                batch=median(a),
                low=min(a),
                high=max(a),
                first=median(b),
                first_low=min(b),
                first_high=max(b),
            )
        )
    return tables, runs


def stress(rows, names):
    results = []
    by = grouped(rows, "method sample")
    ensure(set(by) == {(k, g) for k in names for g in ("uniform", "boundary")})
    for name in names:
        for label in ("uniform", "boundary"):
            r = by[name, label]
            v = {
                k: total(r, k)
                for k in (
                    "queries",
                    "proved",
                    "wrong",
                    "matched",
                    "unresolved",
                    "refined",
                    "reads",
                    "first_loss",
                    "final_loss",
                )
            }
            ensure(len({x["book"] for x in r}) == len(r))
            ensure(v["queries"] == (1898 if label == "uniform" else 25366))
            if name not in ("matrix", "compiled"):
                ensure(
                    v["queries"] == v["proved"] + v["unresolved"]
                    and v["proved"] == v["wrong"] + v["matched"]
                )
            results.append(
                dict(
                    method=name,
                    sample=label,
                    books=len(r),
                    **v,
                    excess=peak(r, "excess"),
                    rounding=peak(r, "rounding"),
                )
            )
    return results


def main(split, export):
    ensure(split in ("val", "test"))
    check_seals("CONE-TEST", "CONE-ANALYSIS", "CONE-SERVICE", "CONE-" + split.upper() + "-READ")
    prefix = "cone_" + split + "_"
    designs = variants(split)
    with gzip.open(RESULTS / (prefix + "points.csv.gz"), "rt") as f:
        points = list(csv.DictReader(f))
    tables, runs = main_table(
        split, designs, points, records(prefix + "records"), records(prefix + "times")
    )
    if split == "val" and export:
        ensure(not SELECT.exists())
        SELECT.write_text(json.dumps(choices(tables), indent=2) + "\n")
    target = json.loads(SELECT.read_bytes())
    if split == "val":
        ensure(target == choices(tables))
    results = dict(summary=tables, comparison=list(comparisons(tables, runs, target)))
    if split == "test":
        results["checks"] = stress(records(prefix + "stress"), (*ORIGINAL, *designs))
    print("choice", target)
    for label, data in results.items():
        key = prefix + label
        if export:
            write(key, data)
        print(key, compare(records(key), data))


if __name__ == "__main__":
    ensure(len(sys.argv) == 2 or (len(sys.argv) == 3 and sys.argv[2] == "export"))
    main(sys.argv[1], len(sys.argv) == 3)
