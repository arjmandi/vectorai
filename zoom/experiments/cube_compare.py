"""Independent decision replay from the released grades and out-of-fold predictions."""

import csv
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from src.cube_compare import pooled, summarize
from src.cube_decision import effective, scenarios
from src.cube_models import LABELS, MODELS, recover, split_blocks
from src.cube_solve import D, centered, certificate
from src.cube_table import read
from src.data import RESULTS
from src.vertex_study import verify

from .common import write


def rows(prefix, name, table, task=None):
    with (RESULTS / f"{prefix}{name}.csv").open(newline="") as src:
        data = [x for x in csv.DictReader(src) if task is None or x["task"] == task]
    data.sort(key=lambda t: int(t["item"]))
    if not np.array_equal(table.item, [int(x["item"]) for x in data]) or not np.array_equal(
        table.book, [int(x["book"]) for x in data]
    ):
        raise ValueError("Check work and question assignments")
    if "group" in data[0]:
        group = [int(x["group"]) for x in data]
        if not np.array_equal(group, table.book if table.n > 2 else np.arange(table.n)):
            raise ValueError("Unmatched forecast fold")
    return data


def inputs(prefix, table):
    forecasts = {}
    for task in MODELS:
        members = rows(prefix, "forecast", table, task)
        width = int(members[0]["width"])
        cols = np.array([[float(x[f"x{j}"]) for j in range(32)] for x in members])
        if set(int(x["width"]) for x in members) != {width} or np.any(cols[:, width:]):
            raise ValueError("Incorrect number of model outputs")
        forecasts[task] = cols[:, :width]
    visible = rows(prefix, "follow", table)
    first = np.array([int(x["first"]) for x in visible])
    status = np.array([int(x["abstain"]) for x in visible])
    after = np.array([[float(x[f"gain{j}"]) for j in range(16)] for x in visible])
    if not np.array_equal(table.unknown[np.arange(table.n), first], status):
        raise ValueError("Unmatched first-stage decision")
    if any(
        v != 0
        for i, mask in enumerate(first)
        for t, v in enumerate(after[i])
        if t == mask or t & mask != mask
    ):
        raise ValueError("Unpurchased reply forecast on an invalid upgrade")
    men = rows(prefix, "fixed", table)
    fixed = {k: np.array([int(row[k]) for row in men]) for k in men[0] if k not in ("item", "book")}
    for mask in range(16):
        if not np.all(fixed[f"mask{mask}"] == mask):
            raise ValueError("Wrong screen")
    for name, a in fixed.items():
        if name.startswith("mask") or name == "abstain_all":
            continue
        if not all(int(x).bit_count() == int(name[-1]) for x in a):
            raise ValueError("Invalid group size")
    return forecasts, first, after, fixed


def prediction_error(table, g, values):
    truth = table.f1
    audit = certificate(g, truth)
    stats = []
    for i, q in enumerate(table.item):
        stats.append(dict(item=q, book=table.book[i], **{k: v[i] for k, v in audit.items()}))
    diagnostics = []
    for name in LABELS:
        residual = values[name] - truth
        delta = residual @ D.T
        centered_r = centered(residual)
        y = values[name][:, 1:]
        optimal = np.argmax(y, axis=1) + 1
        grade = truth[np.arange(table.n), optimal]
        best = truth[:, 1:].max(axis=1)
        diagnostics.append(
            dict(
                label=name,
                rmse=np.sqrt(np.mean(centered_r**2)),
                edge_rmse=np.sqrt(np.mean(delta**2)),
                mae=np.mean(abs(centered_r)),
                worst_gap=np.mean(np.ptp(residual, axis=1)),
                achieved=grade.mean(),
                best=best.mean(),
                losses=int((best > grade).sum()),
            )
        )
    return stats, diagnostics


def collect(table, values, first, follow, static, pilot):
    panels, logs = {}, []
    for group, _, test in split_blocks(table.book, pilot):
        subset = table.subset(test)
        local = {k: x[test] for k, x in values.items()}
        for metrics, record in scenarios(subset, local, first[test], follow[test]):
            key = (record["label"], record["pct"])
            if key not in panels:
                panels[key] = {k: np.full(table.n, np.nan) for k in metrics}
            for k, y in metrics.items():
                target = panels[key][k]
                if not np.isnan(target[test]).all():
                    raise ArithmeticError("Duplicate paid answer")
                target[test] = y
            logs.append(dict(group=group, n=subset.n, **record))
    if len(panels) != 66 or not all(
        np.isfinite(v).all() for p in panels.values() for v in p.values()
    ):
        raise ArithmeticError("Incomplete decision paths")
    for k, a in static.items():
        panels[k, 0] = effective(table, a)
    return panels, logs


def run(phase):
    verify("CUBE-COMPARE.sha256")
    verify(f"CUBE-{phase.upper()}-REPLIES.sha256")
    verify(f"CUBE-{phase.upper()}-LEARNED.sha256")
    prefix = f"cube_{phase}_"
    table = read(phase)
    forecasts, first, follow, static = inputs(prefix, table)
    begin = perf_counter()
    estimates = recover(forecasts)
    solved = perf_counter()
    audit, losses = prediction_error(table, forecasts["edge"], estimates)
    write(prefix + "bound", audit)
    write(prefix + "errors", losses)
    panels, logs = collect(table, estimates, first, follow, static, phase == "pilot")
    write(prefix + "allocations", logs)
    print("readout", round(solved - begin, 5), round(perf_counter() - solved, 3), flush=True)
    best, receipt = pooled(table)
    write(prefix + "minimum", [receipt])
    decisions = []
    for i, item in enumerate(table.item):
        plan = dict(book=table.book[i], item=item, pooled=best.index[i])
        for (k, pct), p in panels.items():
            if pct:
                plan[f"{k}_{pct}"] = int(p["final"][i])
        decisions.append(plan)
    write(prefix + "paid", decisions)
    stats, mixtures, effects = summarize(table, panels)
    for label, output in (("plans", stats), ("mixtures", mixtures), ("effects", effects)):
        write(prefix + label, output)
    effect = pd.DataFrame(effects)
    by_policy = pd.DataFrame(stats)
    primary = by_policy.loc[
        (by_policy.pct == 60) | by_policy.label.isin(("initial", "mask15", "minimum")),
        ["label", "pct", "f1", "em", "input_share", "time_share", "upgrades"],
    ]
    print(primary.to_string(index=False))
    print(effect.head(4).to_string(index=False))
    print("pooled minimum", receipt)
    if len(by_policy) != 119:
        raise ArithmeticError("Incomplete result")


if __name__ == "__main__":
    run(sys.argv[1])
