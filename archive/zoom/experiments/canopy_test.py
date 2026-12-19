"""Replay the second set of preselected controls with identical paid outcomes."""

import csv
import gzip
import io
import json
from collections import defaultdict
from hashlib import sha256

import numpy as np

from src.beacon_field import SIZE
from src.beacon_panel import build, development
from src.beacon_record import PANELS, read
from src.beacon_stats import benchmark
from src.canopy import require
from src.canopy_use import FAMILIES, restore, solve
from src.canopy_verify import (
    append_grounded,
    diagnostics,
    intervals,
    observed_risks,
    predictive,
    utilities,
)
from src.data import OUT, RESULTS
from src.velocity_store import check_seals

from .beacon_grade import predictions, single
from .beacon_select import frozen
from .beacon_test import aggregate, commit, load
from .canopy_fit import recover
from .common import write

REFERENCE = (
    "subset_target",
    "raw_target",
    "subset_at100",
    "raw_at100",
    "direct_target",
    "prefix5_target",
    "greedy_target",
    "gap_locator",
    "gap_retrieval",
)


def choices():
    return (
        ["canopy_" + k + "_target" for k in FAMILIES]
        + [
            "canopy_" + k + "_at" + cap
            for k in ("entropy", "independent", "common", "shared", "single", "none")
            for cap in ("050", "090", "100")
        ]
        + [*REFERENCE, "retrieval_0", "retrieval_1", "retrieval_8", "locator_1", "learned_1"]
    )


def select(y, est, rules, batch=128):
    masks = solve(y, est, [s for _, s in rules], batch)
    return [
        ("canopy_" + s.family + "_" + tag, mask)
        for (tag, s), mask in zip(rules, masks, strict=True)
    ]


def plans():
    """Compute every purchase for all panels before opening the paid replies and grades."""
    policies = restore(json.loads((OUT / "canopy-settings.json").read_text()))
    using = {p: single(p) for p in PANELS}
    trial = commit(using, frozen(), load())
    reader = recover()
    hashes = []
    output = {}
    for panel, (y, _, jobs) in trial.items():
        forecast = reader(y)
        decisions = select(y, forecast, policies)
        decisions.extend((k, m) for k, m, _, fixed in jobs if fixed or k in REFERENCE)
        require(
            len(decisions)
            == len(set(k for k, m in decisions))
            == len(policies) + 27 + len(REFERENCE),
            "Missing decisions",
        )
        for key, m in decisions:
            require(m.shape == (len(y["question"]),) and m.dtype == np.uint8, "Unexpected masks")
            hashes.append(
                dict(panel=panel, method=key, n=len(m), sha256=sha256(m.tobytes()).hexdigest())
            )
        output[panel] = (y, forecast, decisions)
        print(panel, len(decisions), "decisions ready", flush=True)
    return using, output, hashes


def collect(panel, ledger, decisions, entries, counts):
    for key, m in decisions:
        outcome = ledger.choose(m)
        counts[key, panel] = np.bincount(SIZE[m], minlength=9)
        entries[key].extend(
            dict(panel=panel, method=key, **row) for row in append_grounded(ledger, outcome)
        )


def articles(entries):
    file = RESULTS / "canopy_articles.csv.gz"
    with gzip.GzipFile(filename=str(file), mode="wb", mtime=0) as f, io.TextIOWrapper(f) as stream:
        writer = csv.DictWriter(stream, fieldnames=next(iter(entries.values()))[0].keys())
        writer.writeheader()
        for values in entries.values():
            writer.writerows(values)
    with gzip.open(file, "rt") as f:
        rows = list(csv.DictReader(f))
    out = defaultdict(list)
    for row in rows:
        out[row["method"]].append(
            {k: v if k in ("panel", "method") else float(v) for k, v in row.items()}
        )
    require(dict(entries) == dict(out), "Grade sums changed on disk")
    return out


def enhanced(entries, counts, panels):
    result = aggregate(entries, counts, panels)
    for row in result:
        p = row["panel"]
        items = [r for r in entries[row["method"]] if p == "pooled" or r["panel"] == p]
        for k in ("grounded", "grounded_delta"):
            row[k] = sum(v[k] for v in items) / row["n"]
        require(
            row["grounded"] <= row["f1"] + 1e-12 and row["grounded"] <= row["source"] + 1e-12,
            "Invalid attribution",
        )
        row["incidental"] = row["f1"] - row["grounded"]
    return result


def compare(rows):
    with (RESULTS / "beacon_summary.csv").open() as f:
        old = {(x["panel"], x["method"]): x for x in csv.DictReader(f)}
    seen = 0
    for v in rows:
        if v["method"].startswith("canopy_"):
            continue
        baseline = old[v["panel"], v["method"]]
        for key, x in baseline.items():
            if key not in ("panel", "method"):
                require(float(x) == v[key], "Control mismatch")
        seen += 1
    require(seen == (27 + len(REFERENCE)) * 4, "Missing control entries")
    return seen


def main():
    check_seals(
        "BEACON-PLAN",
        "BEACON-PANEL",
        "BEACON-SELECT",
        "BEACON-GRADE",
        "BEACON-TEST",
        "CANOPY-PLAN",
        "CANOPY-CORE-CODE",
        "CANOPY-FIT-CODE",
        "CANOPY-FIT",
        "CANOPY-SELECT-CODE",
        "CANOPY-SELECT",
        "CANOPY-TEST-CODE",
    )
    using, trial, receipt = plans()
    write("canopy_decisions", receipt)
    with (RESULTS / "beacon_receipts.csv").open() as f:
        marks = {z["panel"]: z for z in csv.DictReader(f)}
    entries = defaultdict(list)
    counts = {}
    hidden = []
    scored = []
    calibrated = []
    for panel, (y, forecast, decisions) in trial.items():
        raw = predictions(panel, using[panel], y)
        d = read(panel, "marks", marks[panel])
        args = y, raw, d["scores"], d["source"]
        ledger = build(*args, d["article"])
        collect(panel, ledger, decisions, entries, counts)
        hidden.append(observed_risks(*args))
        scored.extend(dict(panel=panel, **z) for z in predictive(*args, forecast))
        calibrated.extend(
            dict(panel=panel, **z) for z in utilities(y, d["scores"], d["source"], forecast)
        )
        print(panel, len(entries), "readers graded", flush=True)
    data = articles(entries)
    rows = enhanced(data, counts, PANELS)
    matches = compare(rows)
    write("canopy_summary", rows)
    write("canopy_prediction", scored)
    write("canopy_forecast", calibrated)
    write("canopy_grounded", list(intervals(data, choices())))
    names = ("intervals", "envelope", "paired", "decision")
    for name, result in zip(names, benchmark(data, choices()), strict=True):
        write("canopy_" + name, result)
    check = observed_risks(*development("check")[:4])
    evaluation = np.concatenate(hidden)
    density = [
        dict(panel=panel, **item)
        for panel, z in [("check", check), ("evaluation", evaluation)]
        for item in diagnostics(z)
    ]
    write("canopy_survival", density)
    print(
        "verified",
        len(rows),
        "summary rows",
        matches,
        "references matched",
        len(density),
        "diagnostics",
    )


if __name__ == "__main__":
    main()
