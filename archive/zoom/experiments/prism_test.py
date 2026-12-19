"""Solve the scalar field at three numerical resolutions and three information levels."""

import csv
import gzip
import io
from collections import defaultdict

from src.beacon import require
from src.beacon_panel import build
from src.beacon_record import PANELS, read
from src.beacon_stats import benchmark, totals
from src.data import RESULTS
from src.prism_grade import CONTROL, check_bills, commit, experiments, queue
from src.trail_policy import laws
from src.velocity_store import check_seals

from .beacon_grade import observed, predictions, single
from .beacon_select import frozen
from .beacon_test import aggregate
from .common import write
from .lantern_fit import recover
from .reader_replay import compare, load, records, verify

COLUMNS = ("exact", "precision", "refinement", "forecast")
OUTPUT = ("intervals", "envelope", "paired", "decision")


def record(entries):
    path = RESULTS / "prism_articles.csv.gz"
    with gzip.GzipFile(filename=str(path), mode="wb", mtime=0) as f, io.TextIOWrapper(f) as stream:
        writer = csv.DictWriter(stream, fieldnames=next(iter(entries.values()))[0].keys())
        writer.writeheader()
        for v in entries.values():
            writer.writerows(v)
    data = load("prism")
    require(dict(entries) == dict(data), "Article sums changed")
    return data


def attach(entries):
    bank = dict(entries)
    for k, v in load("beacon").items():
        if k.rsplit("_", 1)[0] in ("retrieval", "locator", "learned"):
            bank[k] = v
    for k, v in load("lantern").items():
        if k in CONTROL:
            bank[k] = v
    require(
        set(entries) == set(experiments())
        and set(queue()) <= set(bank)
        and len(bank) == len(entries) + 27 + len(CONTROL),
        "Lost comparison",
    )
    return bank


def rerun():
    data = load("prism")
    summary = records("prism_summary")
    n = verify(data, summary)
    for name, rows in zip(OUTPUT, benchmark(attach(data), queue()), strict=True):
        n += compare(records("prism_" + name), rows)
    # Check that all aggregate counters derive from the same observation budgets.
    stats = {(s["panel"], s["method"]): s for s in summary}
    for control in ("exact", "precision"):
        for r in records("prism_" + control):
            t = stats[r["panel"], r["method"]]
            require(float(t["reads"]) == float(r["reads"]), "Inconsistent read cost")
            n += 1
    group = defaultdict(list)
    for r in records("prism_refinement"):
        group[r["panel"], r["method"]].append(r)
    require(len(group) == 18, "Missing adaptive method")
    for x, records_ in group.items():
        ref = stats[x]
        require(
            len(records_) == 3
            and sum(int(v["n"]) for v in records_) == int(float(ref["n"]))
            and sum(int(v["reads"]) for v in records_)
            == sum(i * int(ref[f"buy{i}"]) for i in range(9)),
            "Incorrect refinement totals",
        )
        n += 1
    print("verified", n, "public rows and checks")


def main():
    check_seals(
        "PRISM-PLAN",
        "PRISM-CORE-CODE",
        "PRISM-DESIGN-CODE",
        "PRISM-DESIGN",
        "PRISM-TEST-CODE",
        "TRAIL-CORE-CODE",
        "TRAIL-SELECT-CODE",
        "BEACON-PANEL",
        "BEACON-GRADE",
        "BEACON-FIT",
        "BEACON-TEST",
        "LANTERN-FIT",
        "LANTERN-TEST",
    )
    model = frozen()
    conditions = recover()
    panel_actions = {}
    sealed = {c: [] for c in COLUMNS}
    for panel in PANELS:
        row = single(panel)
        y = observed(panel, row)
        est = model(y)
        tables = laws(est, conditions, y)
        raw = predictions(panel, row, y)
        actions, logs = commit(panel, est, y, raw, tables, True)
        for k, v in zip(COLUMNS, logs, strict=True):
            sealed[k].extend(v)
        panel_actions[panel] = (y, raw, actions)
    for k in COLUMNS:
        write("prism_" + k, sealed[k])
    marks = {z["panel"]: z for z in records("beacon_receipts")}
    entries, counts = defaultdict(list), {}
    for panel, (y, raw, actions) in panel_actions.items():
        d = read(panel, "marks", marks[panel])
        ledger = build(y, raw, d["scores"], d["source"], d["article"])
        for label, chosen, count in check_bills(ledger, actions):
            counts[label, panel] = count
            entries[label].extend(
                dict(panel=panel, method=label, **t) for t in totals(ledger, chosen)
            )
        print(panel, len(actions), "graded", flush=True)
    data = record(entries)
    write("prism_summary", aggregate(data, counts, PANELS))
    for name, rows in zip(OUTPUT, benchmark(attach(data), queue()), strict=True):
        write("prism_" + name, rows)
    rerun()


if __name__ == "__main__":
    main()
