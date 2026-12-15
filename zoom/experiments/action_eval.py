"""Validation choice, test outcomes and an explicitly retrospective frontier."""

import json
import sys

import numpy as np
import pandas as pd

from src.action_cost import BASE, eligible, route
from src.data import OUT, RESULTS

from .action_data import METRICS, WIDTHS, path
from .action_fit import HEADS, Model, inputs
from .common import bootstrap, write

TOLERANCE = (0, 0.005, 0.01, 0.015, 0.02)
PRICES = (
    0,
    0.001,
    0.002,
    0.004,
    0.006,
    0.008,
    0.01,
    0.012,
    0.014,
    0.016,
    0.02,
    0.025,
    0.03,
    0.04,
    0.05,
    0.065,
    0.08,
    0.1,
    0.13,
    0.16,
    0.22,
    0.3,
)
CUTS = (
    0,
    -0.003,
    -0.01,
    -0.02,
    -0.04,
    -0.06,
    -0.1,
    -0.15,
    -0.18,
    -0.22,
    -0.3,
    -0.4,
    -0.5,
    -0.6,
    -0.75,
    -1,
    -1.5,
    -2,
    -3,
    -5,
)
WEIGHT = (0, 0.125, 0.25, 0.5, 1, 1.5, 2)
GROUP = ("all", "direct", "fixed", "full", "no_skip")
CHOICE = OUT / "action_policy.json"


def summary(a, late, selected):
    wide = np.bincount(selected, minlength=len(BASE)) if selected is not None else None
    tariff = {w: 0.0 for w in ["pointer", *WIDTHS]}
    if wide is not None:
        for i, size in enumerate(wide):
            tariff[BASE[i][0]] += size / len(a)
    return dict(
        n=len(a),
        late_n=late.sum(),
        late_hit=a[late, 2].mean(),
        late_f1=a[late, 1].mean(),
        **dict(zip(METRICS, a.mean(0), strict=True)),
        **tariff,
    )


def menu(table):
    for head in HEADS:
        x, bill, _, conf, _, _ = inputs(table, head)
        expected = Model(head).predict(x, bill)
        for group in GROUP:
            for weight in WEIGHT:
                for price in PRICES:
                    rule = dict(head=head, group=group, weight=weight, price=price)
                    yield head + "_" + group, rule, route(expected, group, weight, price)
        if head == "single":
            for i in range(len(BASE)):
                if not i:
                    continue
                groups = [g for g in GROUP if eligible(g)[i] and g != "no_skip"]
                for cut in CUTS:
                    chosen = np.where(conf >= cut, 0, i)
                    for g in groups:
                        yield "rule_" + g, dict(head="rule", option=i, cut=cut), chosen


def deploy(table, spec):
    head = spec["head"]
    x, bill, _, conf, _, _ = inputs(table, "single" if head == "rule" else head)
    if head == "rule":
        return np.where(conf >= spec["cut"], 0, spec["option"])
    return route(Model(head).predict(x, bill), spec["group"], spec["weight"], spec["price"])


def read(split):
    with np.load(path(split)) as f:
        return dict(f)


def lookup(split, table):
    """The trained policy never opens this score array. It is returned only to the evaluator."""
    z = table["values"]
    stats = []
    save = []
    for key, rule, selected in menu(table):
        a = z[np.arange(len(z)), selected]
        stats.append(dict(kind=key, index=len(save), **summary(a, table["late"], selected)))
        save.append(rule)
    frame = pd.DataFrame(stats)
    return frame, save


def select(which):
    table = read(which)
    z = table["values"]
    base = z[:, -1]
    result = {}
    grid, rules = lookup(which, table)
    grid["miss"] = np.maximum(base[:, 1].mean() - grid.f1, base[:, 2].mean() - grid.hit)
    for name, block in grid.groupby("kind"):
        for tolerance in TOLERANCE:
            subset = block[block.miss <= tolerance + 1e-12]
            ok = len(subset) > 0
            if not ok:
                subset = block[block.miss <= block.miss.min() + 1e-12]
            choice = subset.sort_values(["charge", "miss", "index"]).iloc[0]
            key = f"{name}_{tolerance}"
            result[key] = dict(
                spec=rules[int(choice["index"])],
                passes=bool(ok),
                miss=float(choice.miss),
                selected_on=which,
                cost=float(choice.charge),
                tolerance=float(tolerance),
            )
    if which == "check":
        CHOICE.write_text(json.dumps(result, indent=2) + "\n")
        grid.to_csv(RESULTS / "action_grid.csv", index=False)
    else:
        write(
            "action_hindsight_" + which,
            [
                dict(method=k, **{a: b for a, b in v.items() if a != "spec"})
                for k, v in result.items()
            ],
        )


def assess(split):
    selected = json.loads(CHOICE.read_text())
    table = read(split)
    y = table["values"]
    n = len(y)
    reference = y[:, -1]
    late = table["late"]
    group = table["group"]
    methods = {"fixed8": reference}
    checks = [
        dict(
            method="fixed8", passed_selection=True, tolerance=0.0, **summary(reference, late, None)
        )
    ]
    for key, c in selected.items():
        ids = deploy(table, c["spec"])
        y0 = y[np.arange(n), ids]
        methods[key] = y0
        checks.append(
            dict(
                method=key,
                passed_selection=c["passes"],
                tolerance=c["tolerance"],
                **summary(y0, late, ids),
            )
        )
    frame = pd.DataFrame(checks)
    frame["miss"] = np.maximum(
        reference[:, 1].mean() - frame.f1, reference[:, 2].mean() - frame.hit
    )
    frame["passes"] = frame.miss <= frame.tolerance + 1e-12
    frame.to_csv(RESULTS / f"action_{split}.csv", index=False)
    out = []
    for main in ("single_all", "double_all", "rule_all"):
        for gap in (0, 0.01, 0.015):
            a = main + f"_{gap}"
            for control in (
                "fixed8",
                "single_all",
                "single_direct",
                "single_full",
                "single_no_skip",
                "rule_all",
                "rule_direct",
                "rule_full",
                "rule_fixed",
            ):
                b = control if control == "fixed8" else control + f"_{gap}"
                if a == b:
                    continue
                delta = methods[a] - methods[b]
                for metric in ("f1", "hit", "reads", "tokens", "charge", "late_hit"):
                    values = delta[:, METRICS.index(metric.replace("late_", ""))]
                    mask = late if metric == "late_hit" else np.ones(n, bool)
                    avg, lo, hi = bootstrap(values[mask], group[mask], n=3000)
                    out.append(
                        dict(
                            method=a,
                            control=b,
                            metric=metric,
                            n=mask.sum(),
                            difference=avg,
                            lo=lo,
                            hi=hi,
                        )
                    )
    write("action_" + split + "_diff", out)
    print(
        split,
        frame[
            frame.method.isin(
                [
                    "fixed8",
                    "rule_all_0.01",
                    "rule_direct_0.01",
                    "single_all_0.01",
                    "double_all_0.01",
                    "single_all_0",
                    "double_all_0",
                ]
            )
        ][
            [
                "method",
                "f1",
                "hit",
                "late_hit",
                "reads",
                "tokens",
                "charge",
                "pointer",
                "miss",
                "passes",
            ]
        ]
        .round(5)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("select", "check", "test", "adv", "hindsight")
        if job == "select":
            select("check")
        elif job == "hindsight":
            for part in ("test", "adv"):
                select(part)
        else:
            assess(job)
