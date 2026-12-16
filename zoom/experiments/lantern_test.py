"""Score forecasted initial observations on the frozen three-panel recording."""

import csv
import gzip
import io
import json
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256

import numpy as np

from src.beacon import full_fees, require, strength
from src.beacon_panel import build
from src.beacon_record import PANELS, read
from src.beacon_stats import benchmark
from src.data import OUT, RESULTS
from src.lantern_grade import (
    COMPETITION,
    REFERENCES,
    article_results,
    compare,
    menu,
    response_reliability,
    stage_features,
    summary,
    testing,
    value_curve,
    values,
)
from src.lantern_search import execute
from src.lantern_stage import FAMILIES, labels, prediction, responses
from src.velocity_store import check_seals

from .beacon_grade import observed, predictions, single
from .beacon_select import frozen
from .beacon_test import aggregate
from .common import write
from .lantern_fit import recover
from .reader_replay import compare as close
from .reader_replay import load, records, verify


def options():
    selected = json.loads((OUT / "lantern-settings.json").read_text())
    return menu(labels(selected))


def observe(panel, y, est, tables, raw, jobs):
    """Call the controlled first-read interface, then seal its choices before grading."""
    decisions = {}
    logits = []
    receipts = []
    last = None
    law = None
    for name, policy in jobs:
        key = policy.family
        if key != last:
            law = prediction(est, tables, key) if key in FAMILIES else None
            last = key
        action, fee = execute(y, est, tables, policy, raw, law)
        if action.plan is not None and (name.endswith("_target") or name.startswith("fixed_")):
            logits.extend(dict(panel=panel, **v) for v in response_reliability(name, law, action))
        # Keep the resolution diagnostics. The other plans are unnecessarily large after use.
        first = None if action.site is None else action.site.astype(np.uint8)
        if not name.startswith("fixed_"):
            action = replace(
                action,
                value=None,
                plan=None,
                signal=action.signal.astype(np.uint8) if action.signal is not None else None,
            )
        receipts.append(
            dict(
                panel=panel,
                method=name,
                n=len(action.mask),
                opened=0 if first is None else int((first < 8).sum()),
                first_observation_tokens=fee,
                first_sha="" if first is None else sha256(first.tobytes()).hexdigest(),
                mask_sha=sha256(action.mask.tobytes()).hexdigest(),
            )
        )
        decisions[name] = action, fee
    require(
        len(decisions) == len(jobs)
        and np.array_equal(decisions["fixed_15"][0].mask, decisions["winner_fine_target"][0].mask),
        "Lost or changed decisions",
    )
    return decisions, logits, receipts


def record(entries):
    path = RESULTS / "lantern_articles.csv.gz"
    with gzip.GzipFile(filename=str(path), mode="wb", mtime=0) as f, io.TextIOWrapper(f) as stream:
        writer = csv.DictWriter(stream, fieldnames=next(iter(entries.values()))[0].keys())
        writer.writeheader()
        for v in entries.values():
            writer.writerows(v)
    data = load("lantern", RESULTS)
    require(dict(entries) == dict(data), "Article stats changed")
    return data


def attach(entries):
    bank = dict(entries)
    for stem, items in [("beacon", REFERENCES), ("canopy", COMPETITION)]:
        other = load(stem, RESULTS)
        for k, r in other.items():
            if k in items or (
                stem == "beacon" and k.rsplit("_", 1)[0] in ("retrieval", "locator", "learned")
            ):
                require(k not in bank, "Method collision")
                bank[k] = r
    require(
        set(testing()) <= set(bank)
        and len(bank) == len(entries) + 27 + len(REFERENCES) + len(COMPETITION),
        "Lost controls",
    )
    return bank


def grade(panel, est, tables, y, raw, d, jobs, actions):
    ledger = build(y, raw, d["scores"], d["source"], d["article"])
    winners = strength(y, raw).argmax(1)
    fees = full_fees(y)
    groups = {}
    costs = {}
    contrasts = []
    for name, s in jobs:
        action, fee = actions[name]
        charges, total = stage_features(fees, action)
        costs[name, panel] = np.bincount(total, minlength=9)
        groups[name] = article_results(panel, name, ledger, action, charges, fee)
        if name.startswith("fixed_"):
            law = prediction(est, tables, s.family)
            measures = values(name, s, est, law, action, ledger, winners)
            contrasts.append(dict(panel=panel, **measures))
    return groups, costs, contrasts


def rerun():
    """Only public article sums are needed to reproduce the paired analysis."""
    data = load("lantern")
    n = verify(data, records("lantern_summary"), True)
    baseline = {(t["panel"], t["method"]): t for t in records("beacon_summary")}
    summaries = [
        {k: v if k in ("panel", "method") else float(v) for k, v in row.items()}
        for row in records("lantern_summary")
    ]
    checks = compare(summaries, baseline)
    for name, rows in zip(
        ("intervals", "envelope", "paired", "decision"),
        benchmark(attach(data), testing()),
        strict=True,
    ):
        n += close(records("lantern_" + name), rows)
    print("verified", n, "rows", checks, "no-observation controls")


def main():
    check_seals(
        "BEACON-PANEL",
        "BEACON-GRADE",
        "BEACON-FIT",
        "BEACON-TEST",
        "CANOPY-TEST",
        "LANTERN-PLAN",
        "LANTERN-FIT-CODE",
        "LANTERN-FIT",
        "LANTERN-DECISION-CODE",
        "LANTERN-SELECT",
        "LANTERN-TEST-CODE",
    )
    jobs = options()
    policy = dict(jobs)["winner_fine_target"]
    model = frozen()
    conditional = recover()
    records_by_panel = {}
    price = []
    calibration = []
    receipts = []
    for panel in PANELS:
        row = single(panel)
        y = observed(panel, row)
        est = model(y)
        tables = responses(conditional, y)
        price.extend(dict(panel=panel, **item) for item in value_curve(est, tables, policy))
        raw = predictions(panel, row, y)
        selected, forecast, receipt = observe(panel, y, est, tables, raw, jobs)
        records_by_panel[panel] = (est, tables, y, raw, selected)
        receipts.extend(receipt)
        calibration.extend(forecast)
        print(panel, len(selected), "staged", flush=True)
    write("lantern_decisions", receipts)
    write("lantern_curve", price)
    write("lantern_calibration", calibration)
    marks = {z["panel"]: z for z in records("beacon_receipts")}
    entries = defaultdict(list)
    counts = {}
    contrasts = []
    for panel, (est, tables, y, raw, selected) in records_by_panel.items():
        d = read(panel, "marks", marks[panel])
        rows, costs, diag = grade(panel, est, tables, y, raw, d, jobs, selected)
        for k, v in rows.items():
            entries[k].extend(v)
        counts.update(costs)
        contrasts.extend(diag)
        print(panel, "graded", len(diag), "levels", flush=True)
    data = record(entries)
    aggregates = summary(aggregate(data, counts, PANELS), data)
    write("lantern_summary", aggregates)
    write("lantern_resolution", contrasts)
    augmented = attach(data)
    for name, rows in zip(
        ("intervals", "envelope", "paired", "decision"),
        benchmark(augmented, testing()),
        strict=True,
    ):
        write("lantern_" + name, rows)
    rerun()


if __name__ == "__main__":
    main()
