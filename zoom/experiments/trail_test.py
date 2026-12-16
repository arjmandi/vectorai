"""Grade an independent decision at every paid step on the three controlled recordings."""

import csv
import gzip
import io
import json
from collections import defaultdict

import numpy as np

from src.beacon import require, strength
from src.beacon_field import SIZE
from src.beacon_panel import build
from src.beacon_record import PANELS, read
from src.beacon_stats import benchmark
from src.data import OUT, RESULTS
from src.trail_grade import (
    COMPETITION,
    PARENT,
    REFERENCES,
    diagnostics,
    extra,
    fixed,
    jobs,
    precommit,
    queue,
    receipt,
    totals,
)
from src.trail_policy import labels, laws
from src.velocity_store import check_seals

from .beacon_grade import observed, predictions, single
from .beacon_select import frozen
from .beacon_test import aggregate
from .common import write
from .lantern_fit import recover
from .reader_replay import compare, load, records, verify


def options():
    return jobs(labels(json.loads((OUT / "trail-settings.json").read_text())))


def record(entries):
    path = RESULTS / "trail_articles.csv.gz"
    with gzip.GzipFile(filename=str(path), mode="wb", mtime=0) as f, io.TextIOWrapper(f) as stream:
        writer = csv.DictWriter(stream, fieldnames=next(iter(entries.values()))[0].keys())
        writer.writeheader()
        for v in entries.values():
            writer.writerows(v)
    data = load("trail", RESULTS)
    require(dict(entries) == dict(data), "Article stats changed")
    return data


def attach(entries):
    bank = dict(entries)
    for stem, items in [("beacon", REFERENCES), ("canopy", COMPETITION), ("lantern", PARENT)]:
        other = load(stem, RESULTS)
        for k, r in other.items():
            if k in items or (
                stem == "beacon" and k.rsplit("_", 1)[0] in ("retrieval", "locator", "learned")
            ):
                require(k not in bank, "Method collision")
                bank[k] = r
    require(
        set(queue()) <= set(bank)
        and len(bank) == len(entries) + 27 + len(REFERENCES) + len(COMPETITION) + len(PARENT),
        "Lost controls",
    )
    return bank


def rerun():
    """Only public article sums are needed to reproduce this analysis."""
    data = load("trail")
    summary = records("trail_summary")
    n = verify(data, summary, True)
    clean = [
        {k: v if k in ("panel", "method") else float(v) for k, v in row.items()} for row in summary
    ]
    check = list(extra(clean, data, options()))
    n += compare(summary, check)
    for name, rows in zip(
        ("intervals", "envelope", "paired", "decision"),
        benchmark(attach(data), queue()),
        strict=True,
    ):
        n += compare(records("trail_" + name), rows)
    print("verified", n, "checks including two checks per summary row")


def main():
    check_seals(
        "BEACON-PANEL",
        "BEACON-GRADE",
        "BEACON-FIT",
        "BEACON-TEST",
        "CANOPY-TEST",
        "LANTERN-PLAN",
        "LANTERN-FIT",
        "LANTERN-TEST",
        "TRAIL-PLAN",
        "TRAIL-CORE-CODE",
        "TRAIL-SELECT-CODE",
        "TRAIL-SELECT",
        "TRAIL-TEST-CODE",
    )
    settings = options()
    model = frozen()
    conditional = recover()
    batch = {}
    receipts = []
    for panel in PANELS:
        row = single(panel)
        y = observed(panel, row)
        est = model(y)
        tables = laws(est, conditional, y)
        raw = predictions(panel, row, y)
        actions = precommit(y, est, tables, raw, settings)
        receipts.extend(dict(panel=panel, **receipt(k, a)) for k, a in actions.items())
        batch[panel] = (y, est, tables, raw, actions)
        print(panel, len(actions), "unprivileged decisions", flush=True)
    require(not any(row["privileged"] for row in receipts), "Premature use of truth")
    write("trail_choices", receipts)
    marks = {z["panel"]: z for z in records("beacon_receipts")}
    entries = defaultdict(list)
    counts = {}
    contrasts = []
    privileged = []
    for panel, (y, est, tables, raw, actions) in batch.items():
        d = read(panel, "marks", marks[panel])
        ledger = build(y, raw, d["scores"], d["source"], d["article"])
        winner = strength(y, raw).argmax(1)
        ideal = dict(source=d["source"], winner=np.arange(8) == winner[:, None])
        all_ = diagnostics(y, est, tables, raw, settings, ideal, actions)
        privileged.extend(dict(panel=panel, **receipt(k, a)) for k, a in all_.items() if a.ideal)
        for label, decision in all_.items():
            counts[label, panel] = np.bincount(SIZE[decision.mask], minlength=9)
            entries[label].extend(totals(panel, label, ledger, decision))
        contrasts.extend(fixed(panel, ledger, est, winner, settings, all_))
        print(panel, len(all_), "graded", flush=True)
    require(
        len(privileged) == 39 and all(t["privileged"] for t in privileged), "Missing ideal control"
    )
    write("trail_ideal", privileged)
    data = record(entries)
    aggregates = list(extra(aggregate(data, counts, PANELS), data, settings))
    write("trail_summary", aggregates)
    write("trail_fixed", contrasts)
    for name, rows in zip(
        ("intervals", "envelope", "paired", "decision"),
        benchmark(attach(data), queue()),
        strict=True,
    ):
        write("trail_" + name, rows)
    rerun()


if __name__ == "__main__":
    main()
