"""Reproduce the exact posterior, reference and price experiments."""

import csv
import gc
import gzip
import io
from hashlib import sha256
from time import perf_counter

from src.ceiling import (
    STOP,
    Costs,
    Q,
    bayes,
    bellman,
    bounds,
    certify,
    check,
    grid_law,
    imposed,
    measures,
)
from src.ceiling_cases import random_case
from src.data import RESULTS
from src.velocity_store import check_seals

from .common import write

PRICES = (0, Q(1, 256), Q(1, 64), Q(1, 16), Q(1, 4), 1)
STEPS = (1, 2, 4, 8, 16, 64, 256)


def check_one(sites, price):
    start = perf_counter()
    case = Costs.initial(sites, price)
    direct = bayes(sites, price)
    value = bellman(sites, price)
    check(direct == value, "Posterior changed")
    first = perf_counter()
    proof = certify(case)
    out = measures(case, proof)
    clip = proof.clip(case)
    fields = grid_law(clip, case.floor)
    second = perf_counter()
    check(imposed(case.laws, proof.prices, case.floor) == out["charged"], "Bad relaxation")
    check(
        out["stop"] <= direct.value <= out["charged"] <= out["independent"] <= out["free"]
        and out["charged"] <= out["separate"],
        "Price ordering",
    )
    identity = repr((sites, price, direct, proof, fields))
    info = dict(
        bayes=first - start,
        proof=second - first,
        sha=sha256(identity.encode()).hexdigest(),
        optimal=",".join(map(str, direct.optimal)),
        optimum=float(direct.value),
        can_stop=int(STOP in direct.optimal),
        must_stop=int(direct.optimal == (STOP,)),
        stop_upper=int(out["charged"] == out["stop"]),
        stop_naive=int(out["independent"] == out["stop"]),
        stop_free=int(out["free"] == out["stop"]),
        sharp=int(out["charged"] == direct.value),
        gains=int(out["charged"] < out["independent"]),
        knots=len(fields[0]),
        **{k: float(v) if k != "size" else v for k, v in out.items()},
    )
    lines = []
    n = len(sites)
    for k in STEPS:
        a, b = bounds(k, fields)
        goal = out["charged"] - out["stop"]
        check(
            a <= goal <= b and b - a <= (out["separate"] - out["stop"]) * Q(n - 1, n * k),
            "Grid error",
        )
        lines.append(
            dict(
                steps=k,
                low=float(a),
                high=float(b),
                gap=float(b - a),
                middle=float(abs((a + b) / 2 - goal)),
                beyond=int(b - a < out["charged"] - direct.value),
            )
        )
    return info, lines


def main():
    check_seals("CEILING-PLAN", "CEILING-TEST-PLAN", "CEILING-EXACT-CODE")
    rows = []
    stages = []
    beginning = perf_counter()
    for n in range(2, 6):
        for m in (2, 3):
            for seed in range(6000, 6032):
                for equal in (True, False):
                    sites = random_case(seed, n, m, equal)
                    for price in PRICES:
                        j = len(rows)
                        record, grid = check_one(sites, price)
                        rows.append(
                            dict(
                                row=j,
                                n=n,
                                states=m,
                                seed=seed,
                                equal=int(equal),
                                price=float(price),
                                **record,
                            )
                        )
                        stages.extend(dict(row=j, **r) for r in grid)
                if seed % 8 == 7:
                    gc.collect()
                    print(n, m, seed, len(rows), round(perf_counter() - beginning, 3), flush=True)
    check(len(rows) == 3072 and len(stages) == len(rows) * len(STEPS), "Missing cases")
    write("ceiling_exact", rows)
    file = RESULTS / "ceiling_grid.csv.gz"
    with gzip.GzipFile(filename=str(file), mode="wb", mtime=0) as f, io.TextIOWrapper(f) as stream:
        writer = csv.DictWriter(stream, fieldnames=stages[0])
        writer.writeheader()
        writer.writerows(stages)
    with gzip.open(file, "rt") as fp:
        for old, new in zip(csv.DictReader(fp), stages, strict=True):
            check(old == {k: str(v) for k, v in new.items()}, "Round trip")
    print("checked", len(rows), len(stages), flush=True)


if __name__ == "__main__":
    main()
