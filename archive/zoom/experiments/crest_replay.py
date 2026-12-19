"""Reconstruct the pooled cost envelopes from anonymous story marginals."""

import csv
import hashlib
import math
from collections import defaultdict
from itertools import accumulate
from pathlib import Path

from src.crest import combine, ensure, until_twice

ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT / "results" / ("crest_" + name + ".csv")).open(newline="") as s:
        yield from csv.DictReader(s)


def blocks(checks):
    group = defaultdict(list)
    for r in rows("books"):
        k = r["method"], r["setting"]
        i = int(r["article"])
        n = int(r["n"])
        ensure(i == len(group[k]) and n == int(checks[i]["n"]))
        d = [int(v) for v in r["increments"].split("|") if v]
        ensure(len(d) == int(r["cap"]) == (n if k[1] == "open" else n * 60 // 100))
        v = list(accumulate(d, initial=int(r["protected"])))
        ensure(v[-1] == int(r["maximum"]))
        group[k].append(v)
    ensure(len(group) == 18 and all(len(v) == 86 for v in group.values()))
    return {k: combine(v) for k, v in group.items()}


def verify():
    for line in (ROOT / "CREST-TRIAL.sha256").read_text().splitlines():
        h, name = line.split("  ", 1)
        ensure(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == h)
    checks = list(rows("checks"))
    ensure([int(x["article"]) for x in checks] == list(range(86)))

    def total(k):
        return sum(int(r[k]) for r in checks)

    n = total("n")
    full = total("work") * 36
    native = total("native")
    ensure(
        n == 1552
        and total("predictions") == 56 * n
        and total("changed") == 0
        and native == 740660015202304
    )
    by = blocks(checks)
    index = defaultdict(int)
    for r in rows("frontier"):
        k = r["method"], r["setting"]
        d = index[k]
        amount = by[k][d]
        ensure(
            int(r["changes"]) == d and amount == int(r["saved"]) and full - amount == int(r["cost"])
        )
        index[k] += 1
    ensure(index == {k: len(v) for k, v in by.items()})
    count = 0
    for r in rows("summary"):
        v = by[r["method"], r["setting"]]
        cap = len(v) - 1
        limit = n * int(r["percent"]) // 100
        cost = full - v[min(cap, limit)]
        ensure(int(r["cap"]) == cap and int(r["changes"]) == limit and int(r["cost"]) == cost)
        ensure(
            int(r["needed"]) == until_twice(v, full, native)
            and int(r["twice"]) == int(2 * cost <= native)
        )
        ensure(math.isclose(float(r["speed"]), native / cost, rel_tol=1e-14))
        count += 1
    ensure(count == 108)
    for r in rows("calibration"):
        c = int(r["stories"])
        ensure(int(r["cap"]) == sum(int(x["n"]) * (c + 1) // 100 for x in checks))
        amounts = [int(r[k]) for k in ("exact", "allowed", "any")]
        ensure(full >= amounts[0] >= amounts[1] >= amounts[2] >= full // 3)
        if c in (59, 99):
            v = by[r["method"], "open" if c == 99 else "capped"]
            ensure([full - v[i] for i in (0, 15, -1)] == amounts)
    heights = defaultdict(int)
    for r in rows("depths"):
        k = r["method"], r["target"]
        heights[k] += int(r["n"])
        ensure(int(r["by_now"]) == heights[k] - (int(r["n"]) if int(r["depth"]) == 0 else 0))
    ensure(len(heights) == 17 and set(heights.values()) == {n})
    for r in rows("grades"):
        tol = int(r["points"])
        cost = int(r["cost"])
        ensure(
            int(r["base"]) == full // 3
            and full // 3 + int(r["hard_fee"]) + int(r["rest_fee"]) == cost
        )
        ensure(
            int(r["total"])
            == total("correct") - n * tol // 100
            <= int(r["correct"])
            <= int(r["possible"])
        )
        ensure(
            int(r["hard_target"])
            == total("hard_correct") - total("hard") * tol // 100
            <= int(r["hard"])
            <= int(r["possible_hard"])
        )
        ensure(
            int(r["twice"]) == int(2 * cost <= native)
            and math.isclose(native / cost, float(r["speed"]), rel_tol=1e-14)
        )
    print(
        "verified", len(by), "frontiers", sum(index.values()), "budgets", count, "rows", flush=True
    )


if __name__ == "__main__":
    verify()
