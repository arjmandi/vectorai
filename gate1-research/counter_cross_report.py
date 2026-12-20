"""State and response effects when exchanging only the chosen plan or only the law."""

import argparse
import json

import numpy as np
from counter_cross import MODES, SIDES, names, target, validate
from counter_report import collect, pair, weigh
from qa_report import DRAWS, draws, gain
from surface_fit import ROOT

from common import digest, save_csv, save_json, verify

ARMS = tuple(f"{w}_{r}" for w in MODES for r in MODES)
EDGES = (
    ("replace_reader_field_plan", "field_prior", "field_field"),
    ("replace_reader_prior_plan", "prior_prior", "prior_field"),
    ("replace_plan_field_reader", "prior_field", "field_field"),
    ("replace_plan_prior_reader", "prior_prior", "field_prior"),
    ("replace_both", "prior_prior", "field_field"),
)
MEASURES = ("rrse", "correct", "edited_both", "targets_both", "both", "zoom_mean")
FAMILY = 2 * len(EDGES) * len(MEASURES)
SEED = 909812


def include(row, payload):
    sides = {}
    for s in SIDES:
        readings = payload["sides"][s]
        sides[s] = {**row["sides"][s], "outcomes": readings}
    return {**row, "sides": sides}


def responses(row):
    rows = []
    for j in range(row["questions"]):
        qids = set()
        x = dict(i=row["i"], j=j)
        for m in ARMS:
            a, b = [row["sides"][s]["outcomes"][m] for s in SIDES]
            t, u = a["trace"][j], b["trace"][j]
            qids.update((t["qid"], u["qid"]))
            x[m] = int(t["verified"] and u["verified"])
            x[m + "_before"] = t["verified"]
            x[m + "_after"] = u["verified"]
        if len(qids) != 1:
            raise ValueError("Question alignment failed")
        x["qid"] = qids.pop()
        rows.append(x)
    return rows


def per_date(row):
    entries = []
    for j, k in enumerate(row["positions"]):
        x = dict(i=row["i"], site=k, target=int(k in row["targets"]))
        for m in ARMS:
            a, b = [row["sides"][s]["outcomes"][m] for s in SIDES]
            x[m] = a["edits"][j] * b["edits"][j]
            x[m + "_first"] = a["first_edits"][j] * b["first_edits"][j]
        entries.append(x)
    return entries


def transitions(items):
    return {
        label: dict(
            retained=sum(x[start] * x[end] for x in items),
            gained=sum((1 - x[start]) * x[end] for x in items),
            lost=sum(x[start] * (1 - x[end]) for x in items),
            neither=sum((1 - x[start]) * (1 - x[end]) for x in items),
        )
        for label, end, start in EDGES
    }


def margins(stats):
    for metric in MEASURES:
        z = {k: stats[k][metric] for k in ARMS}
        for label, end, start in EDGES:
            yield dict(
                metric=metric,
                contrast=label,
                **gain(z, end, [start], sign=-1 if metric == "rrse" else 1, adjust=FAMILY),
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cap", type=int, choices=(768, 896))
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--archived", action="store_true")
    args = parser.parse_args()
    scope = "dev" if args.dev else "held"
    stem = f"counter-{scope}-{args.cap}"
    path = ROOT / f"{stem}-cross-check.json"
    receipts = json.loads(path.read_text())
    verify(ROOT / f"{stem}-audit.json", receipts["source"])
    registered = collect(args.cap, dev=args.dev, archived=args.archived)
    trial = []
    for i, (row, item) in enumerate(zip(registered, receipts["rows"], strict=True)):
        receipt, folder = names(scope, i, args.cap)
        p = target(scope, args.cap, i)
        if p.name != item["path"]:
            raise ValueError("Invalid trace")
        payload = json.loads(verify(p, item["sha256"]).read_text())
        validate(payload, row, None if args.archived else folder, receipt)
        trial.append(include(row, payload))
    w = draws([x["group"] for x in registered], SEED + args.cap)
    stats = {}
    summary = []
    for m in ARMS:
        stats[m], line = weigh([pair(r, m) for r in trial], w)
        entries = [r["sides"][s]["outcomes"][m] for r in trial for s in SIDES]
        for k in ("wall_s", "read_s", "solve_s", "qa_s", "lex_s"):
            line[k] = sum(t[k] for t in entries)
        for k in ("peak", "peak_mlx"):
            line[k] = max(t[k] for t in entries)
        summary.append(line)
    for m in MODES:
        original, _ = weigh([pair(r, m) for r in registered], w)
        for k in original:
            np.testing.assert_allclose(original[k], stats[f"{m}_{m}"][k], atol=1e-8, rtol=1e-6)
    q = [x for r in trial for x in responses(r)]
    edits = [x for r in trial for x in per_date(r)]
    for line in summary:
        m = line["method"]
        if sum(x[m] for x in edits) != line["edited_both"] or sum(x[m] for x in q) != line["both"]:
            raise ValueError("Trace counts changed")
    subset = [x for x in q if x["prior_prior"] and not x["field_field"]]
    groups = len(np.unique([x["group"] for x in trial]))
    save_csv(ROOT / f"{stem}-cross-summary.csv", summary)
    save_csv(ROOT / f"{stem}-cross-questions.csv", q)
    save_csv(ROOT / f"{stem}-cross-dates.csv", edits)
    if not args.dev:
        save_csv(ROOT / f"{stem}-cross-limits.csv", list(margins(stats)))
    save_json(
        ROOT / f"{stem}-cross.json",
        dict(
            source=digest(path),
            caps=args.cap,
            reads=8 * len(trial),
            groups=groups,
            draws=0 if args.dev else DRAWS,
            seed=SEED + args.cap,
            adjust=FAMILY,
            answers=transitions(q),
            dates=transitions(edits),
            targeted=transitions([x for x in edits if x["target"]]),
            prior_only=dict(
                total=len(subset),
                reader=sum(x["field_prior"] for x in subset),
                plan=sum(x["prior_field"] for x in subset),
                both_sufficient=sum(x["prior_field"] * x["field_prior"] for x in subset),
                neither_alone=sum((1 - x["prior_field"]) * (1 - x["field_prior"]) for x in subset),
            ),
        ),
    )
    print("verified", stem, len(trial) * 8, len(q), len(edits), flush=True)


if __name__ == "__main__":
    main()
