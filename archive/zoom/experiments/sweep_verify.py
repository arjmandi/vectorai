"""Replay every price comparison from anonymous rank records."""

import csv
import json
import sys
from pathlib import Path
from time import perf_counter

from src.beacon import require
from src.sweep import MODES, PROFILES, read
from src.sweep_check import verify

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "output"


def save(key, rows, export):
    dest = RESULTS / f"sweep_{key}.csv"
    if export:
        with dest.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    with dest.open() as f:
        saved = list(csv.DictReader(f))
    require(
        saved == [{k: str(v) for k, v in row.items()} for row in rows], "Different " + key + " rows"
    )


def main(export=False):
    data, counts = read(OUT / "sweep-ranks.npz")
    old = [
        dict(clock=c, u=u, v=v, **p.inventory())
        for (c, u, v), p in zip(PROFILES, data, strict=True)
    ]
    save("inputs", old, False)
    studies = json.loads((OUT / "sweep-policies.json").read_text())
    require(tuple(t["mode"] for t in studies) == MODES, "Wrong proofs")
    costs = []
    mix = []
    orders = []
    for record in studies:
        start = perf_counter()
        row, active, lower = verify(data, counts, record)
        costs.append(row)
        mix.extend(active)
        orders.extend(lower)
        print(
            row["mode"],
            row["lower"],
            row["upper"],
            row["gap"],
            "seconds",
            round(perf_counter() - start, 3),
            flush=True,
        )
    require(
        all(x["upper"] >= y["lower"] for x, y in zip(costs[:-1], costs[1:], strict=True)),
        "Nested classes",
    )
    save("bounds", costs, export)
    save("mix", mix, export)
    save("inequalities", orders, export)
    print("verified", len(orders), "families and", len(mix), "active policies", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] == ["export"])
