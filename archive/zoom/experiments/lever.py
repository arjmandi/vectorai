"""Measure the two distinct possible gains from perfect information."""

import csv
import json
import sys
from fractions import Fraction
from pathlib import Path
from time import perf_counter

from src.beacon import require
from src.lever import CASES, KINDS, verify
from src.sweep import MODES, read

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
RESULTS = ROOT / "results"
RECORD = OUT / "lever-policies.json"


def store(key, rows, export):
    path = RESULTS / f"lever_{key}.csv"
    if export:
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    with path.open() as f:
        saved = list(csv.DictReader(f))
    require(saved == [{k: str(v) for k, v in row.items()} for row in rows], "Changed " + key)


def propose(data, counts):
    from src.lever_search import generate
    from src.velocity_store import check_seals

    check_seals("SWEEP-INPUT", "SWEEP-INPUT-CODE", "LEVER-PLAN", "LEVER-CODE")
    actions = []
    logs = []
    for mode, kind in CASES:
        t = perf_counter()
        record, rows = generate(data, counts, mode, kind)
        actions.append(record)
        logs.extend(rows)
        print(
            mode,
            kind,
            len(rows),
            rows[-1]["feasible"],
            len(record["actions"]),
            round(perf_counter() - t, 3),
            flush=True,
        )
    store("prices", logs, True)
    RECORD.write_text(json.dumps(actions, sort_keys=True, separators=(",", ":")) + "\n")


def value(row, end):
    return Fraction(int(row[end + "_num"]), int(row[end + "_den"]))


def replay(data, counts, export):
    items = json.loads(RECORD.read_text())
    require(tuple((r["mode"], r["kind"]) for r in items) == CASES, "Incomplete proof")
    bounds, mixtures, prices = [], [], []
    for record in items:
        t = perf_counter()
        bound, share, costs = verify(data, counts, record)
        bounds.append(bound)
        mixtures.extend(share)
        prices.extend(costs)
        print(
            bound["mode"],
            bound["kind"],
            bound["lower"],
            bound["upper"],
            bound["gap"],
            round(perf_counter() - t, 3),
            flush=True,
        )
    lookup = {(r["mode"], r["kind"]): r for r in bounds}
    with (RESULTS / "sweep_bounds.csv").open() as f:
        old = {r["mode"]: r for r in csv.DictReader(f)}
    for mode in MODES:
        ceiling = value(old[mode], "high")
        both = value(lookup[mode, "both"], "low")
        for kind in KINDS:
            r = lookup[mode, kind]
            require(value(r, "low") <= ceiling and value(r, "high") >= both, "Nonnested choices")
            r["previous"] = float(ceiling)
            r["reduction"] = float(ceiling - value(r, "high"))
    for i, mode in enumerate(MODES[1:]):
        for kind in KINDS:
            require(
                value(lookup[MODES[i], kind], "high") >= value(lookup[mode, kind], "low"),
                "Terminal rules out of order",
            )
    store("bounds", bounds, export)
    store("mix", mixtures, export)
    store("inequalities", prices, export)
    print(
        "verified", len(bounds), "intervals", len(mixtures), "active", len(prices), "inequalities"
    )


def main(action):
    data, counts = read(OUT / "sweep-ranks.npz")
    if action == "propose":
        propose(data, counts)
    else:
        require(action in ("export", "verify"), "Unknown mode")
        replay(data, counts, action == "export")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "verify")
