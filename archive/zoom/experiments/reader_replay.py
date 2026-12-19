"""Reproduce the two paired article comparisons directly from the public sums."""

import csv
import gzip
from collections import defaultdict

import numpy as np

from src.beacon_stats import METRICS, benchmark, transforms
from src.canopy import require
from src.canopy_verify import intervals
from src.data import RESULTS

from .beacon_test import queue
from .canopy_test import choices


def count(value):
    n = float(value)
    require(np.isfinite(n) and 0 <= n < 2**53 and n.is_integer(), "Expected an exact study count")
    return int(n)


def records(name, folder=RESULTS):
    f = folder / (name + ".csv")
    with f.open() as stream:
        return list(csv.DictReader(stream))


def compare(expected, observed):
    require(len(expected) == len(observed) > 0, "Row count")
    for a, b in zip(expected, observed, strict=True):
        require(a.keys() == b.keys(), "Column mismatch")
        for key, value in b.items():
            if isinstance(value, str):
                require(value == a[key], key)
            else:
                require(abs(float(a[key]) - value) < 1e-10, key)
    return len(expected)


def load(name, folder=RESULTS):
    with gzip.open(folder / (name + "_articles.csv.gz"), "rt") as stream:
        entries = defaultdict(list)
        for v in csv.DictReader(stream):
            entries[v["method"]].append(
                {k: x if k in ("panel", "method") else float(x) for k, x in v.items()}
            )
    return entries


def verify(entries, rows, extra=False):
    sections = ("part1", "part2", "part3", "pooled")
    require(
        len(rows) == len(entries) * len(sections)
        and {(v["method"], v["panel"]) for v in rows}
        == {(k, p) for k in entries for p in sections},
        "Unexpected summary",
    )
    keys = (*METRICS, "grounded", "grounded_delta") if extra else METRICS
    for v in rows:
        a = entries[v["method"]]
        p = v["panel"]
        b = a if p == "pooled" else [row for row in a if row["panel"] == p]
        require(len(b) == len({(r["panel"], r["article"]) for r in b}), "Duplicate article")
        for key, name in (("n", "n"), ("n_hard", "hard_n"), ("n_late", "late_n")):
            require(sum(r[key] for r in b) == count(v[name]), "Different denominator")
        require(count(v["n"]) == (30000 if p == "pooled" else 10000), "Panel size")
        m = transforms(b, np.ones((1, len(b))), keys)
        for key in keys:
            require(abs(float(v[key]) - m[key][0]) < 1e-10, key)
        freq = [count(v["buy" + str(k)]) for k in range(9)]
        require(
            sum(freq) == count(v["n"])
            and sum(k * t for k, t in enumerate(freq)) == sum(r["reads"] for r in b),
            "Wrong histogram",
        )
    return len(rows)


def main():
    for name, keys in [("beacon", queue()), ("canopy", choices())]:
        entries = load(name)
        rows = verify(entries, records(name + "_summary"), name == "canopy")
        names = ("intervals", "envelope", "paired", "decision")
        for part, values in zip(names, benchmark(entries, keys), strict=True):
            rows += compare(records(name + "_" + part), values)
        if name == "canopy":
            rows += compare(records("canopy_grounded"), list(intervals(entries, keys)))
        print(
            name,
            len(entries),
            "methods",
            len(next(iter(entries.values()))),
            "articles",
            rows,
            "rows checked",
        )


if __name__ == "__main__":
    main()
