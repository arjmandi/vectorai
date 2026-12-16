"""Replay mathematical claims without overwriting timing observations."""

import csv
import gzip
import sys
from itertools import product

from src.ceiling import check
from src.ceiling_cases import random_case
from src.data import RESULTS
from src.native import extension
from src.velocity_store import check_seals

from .ceiling_exact import PRICES, STEPS, check_one
from .ceiling_scale import POWERS, measure
from .reader_replay import records


def verify_row(target, current, variable):
    check(set(target) == set(current), "Missing result column")
    for k, item in current.items():
        if k not in variable:
            check(str(item) == target[k], "Different " + k)
        else:
            check(float(target[k]) >= 0, "Negative time")


def exact():
    filings = records("ceiling_exact")
    settings = product(range(2, 6), (2, 3), range(6000, 6032), (True, False), PRICES)
    with gzip.open(RESULTS / "ceiling_grid.csv.gz", "rt") as fp:
        tests = iter(csv.DictReader(fp))
        for j, (row, case) in enumerate(zip(filings, settings, strict=True)):
            n, m, seed, equal, price = case
            info, rows = check_one(random_case(seed, n, m, equal), price)
            verify_row(
                row,
                dict(row=j, n=n, states=m, seed=seed, equal=int(equal), price=float(price), **info),
                {"bayes", "proof"},
            )
            for item in rows:
                verify_row(next(tests), dict(row=j, **item), set())
        check(next(tests, None) is None, "Extra integration results")
    print(
        "verified",
        len(filings),
        "decisions and",
        len(filings) * len(STEPS),
        "intervals",
        flush=True,
    )


def scale():
    c = extension("ceiling")
    rows = records("ceiling_scale")
    line = 0
    for k in POWERS:
        values = measure(c, 1 << k, 0)
        for rep in range(3 if k <= 18 else 1):
            values["repeat"] = rep
            verify_row(
                rows[line],
                values,
                {"input_ns", "tree_ns", "verify_ns", "quadratic_ns", "verify_bytes", "payload"},
            )
            line += 1
    check(line == len(rows), "Extra scale measurements")
    print("verified", line, "integer rows", flush=True)


if __name__ == "__main__":
    check_seals(
        "CEILING-PLAN",
        "CEILING-TEST-PLAN",
        "CEILING-EXACT-CODE",
        "CEILING-SCALE-CODE",
        "CEILING-EXACT",
        "CEILING-SCALE",
    )
    opt = sys.argv[1:]
    check(opt in ([], ["scale"], ["exact"]), "Use scale, exact, or no arguments")
    if opt != ["scale"]:
        exact()
    if opt != ["exact"]:
        scale()
