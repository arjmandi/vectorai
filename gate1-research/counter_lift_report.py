"""Descriptive factorial effects of hard versus posterior mean lifts. No selection."""

import argparse
import json
from itertools import product

import numpy as np
from counter_cross_report import MEASURES
from counter_lift import MODES, SIDES, merge, originals, path
from counter_report import pair, weigh
from qa_report import DRAWS, draws, gain
from surface_fit import ROOT

from common import digest, save_csv, save_json, verify

LIFTS = ("hard", "soft")
CELLS = list(product(MODES, MODES, LIFTS))
ARMS = ["_".join(x) for x in CELLS]
SEED = 725740
FAMILY = 2 * 12 * len(MEASURES)


def edges():
    for index, name in enumerate(("plan", "reader", "lift")):
        for cell in CELLS:
            choices = LIFTS if index == 2 else MODES
            if cell[index] != choices[0]:
                continue
            other = list(cell)
            other[index] = choices[1]
            yield name, "_".join(cell), "_".join(other)


def pairs(row):
    counts = dict(i=row["i"])
    for j in range(row["questions"]):
        qids = set()
        x = dict(**counts, j=j)
        for arm in ARMS:
            a, b = [row["sides"][s]["outcomes"][arm]["trace"][j] for s in SIDES]
            qids.update((a["qid"], b["qid"]))
            x[arm] = a["verified"] * b["verified"]
        if len(qids) != 1:
            raise ValueError("Mismatched queries")
        yield dict(**x, qid=qids.pop())


def records(row):
    for j, site in enumerate(row["positions"]):
        out = dict(i=row["i"], site=site, target=int(site in row["targets"]))
        for arm in ARMS:
            a, b = [row["sides"][s]["outcomes"][arm] for s in SIDES]
            out[arm] = a["edits"][j] * b["edits"][j]
            out[arm + "_first"] = a["first_edits"][j] * b["first_edits"][j]
        yield out


def describe(rows):
    w = draws([x["group"] for x in rows], SEED + rows[0]["cap"])
    table = {}
    scores = {}
    questions = [q for r in rows for q in pairs(r)]
    dates = [d for r in rows for d in records(r)]
    for name in ARMS:
        scores[name], line = weigh([pair(r, name) for r in rows], w)
        reads = [r["sides"][s]["outcomes"][name] for r in rows for s in SIDES]
        if (
            sum(q[name] for q in questions) != line["both"]
            or sum(d[name] for d in dates) != line["edited_both"]
        ):
            raise ValueError("Inconsistent totals")
        table[name] = dict(
            **line,
            **{
                k: sum(x[k] for x in reads)
                for k in ("wall_s", "read_s", "solve_s", "qa_s", "lex_s")
            },
            peak=max(x["peak"] for x in reads),
            peak_mlx=max(x["peak_mlx"] for x in reads),
        )
    tests = []
    transitions = []
    for label, a, b in edges():
        for metric in MEASURES:
            x = {k: scores[k][metric] for k in (a, b)}
            tests.append(
                dict(
                    type=label,
                    metric=metric,
                    **gain(x, b, [a], -1 if metric == "rrse" else 1, FAMILY),
                )
            )
        for kind, sample in (("edits", dates), ("answers", questions)):
            lost = sum(x[a] * (1 - x[b]) for x in sample)
            regained = sum((1 - x[a]) * x[b] for x in sample)
            transitions.append(
                dict(type=label, metric=kind, old=a, new=b, lost=lost, gained=regained)
            )
        if label == "lift":
            if any(d[a + "_first"] != d[b + "_first"] for d in dates):
                raise ValueError("Initial direction should be identical")
    if len(tests) * 2 != FAMILY:
        raise ValueError("Missing comparisons")
    return dict(
        questions=questions,
        dates=dates,
        summary=list(table.values()),
        transitions=transitions,
        limits=tests,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cap", type=int, choices=(768, 896))
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--archived", action="store_true")
    args = parser.parse_args()
    scope = "dev" if args.dev else "held"
    stem = f"counter-{scope}-{args.cap}-lift"
    start = ROOT / f"{stem}-check.json"
    files = json.loads(start.read_text())
    rows = []
    for (row, cross, folder, source), item in zip(
        originals(scope, args.cap, args.archived), files["records"], strict=True
    ):
        p = path(scope, row["i"], args.cap)
        if p.name != item["path"]:
            raise ValueError("Wrong order")
        alt = json.loads(verify(p, item["sha256"]).read_text())
        if alt["source"] != source:
            raise ValueError("Mismatched parent")
        rows.append(merge(row, cross, alt, folder))
    data = describe(rows)
    for name, results in data.items():
        if not (args.dev and name == "limits"):
            save_csv(ROOT / f"{stem}-{name}.csv", results)
    save_json(
        ROOT / f"{stem}.json",
        dict(
            source=digest(start),
            groups=len(np.unique([x["group"] for x in rows])),
            paired=len(rows),
            new_reads=len(rows) * 8,
            all_reads=len(rows) * 16,
            questions=len(data["questions"]),
            dates=len(data["dates"]),
            seed=SEED + args.cap,
            draws=0 if args.dev else DRAWS,
            family=FAMILY,
        ),
    )
    print("verified", len(rows), len(rows) * 16, len(data["limits"]))


if __name__ == "__main__":
    main()
