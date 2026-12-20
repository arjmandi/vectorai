"""Paired effect of a second shared projection on otherwise identical records."""

import argparse
import json

import numpy as np
from front_read import SHEET, complete
from front_write import RATES
from qa_report import draws, gain
from state_run import ARMS, paths, verify_case
from surface_fit import ROOT

from common import save_csv, save_json

ENDPOINTS = (
    "correct",
    "binding_verified",
    "binding_48",
    "binding_112",
    "binding_224",
    "neural_verified",
)
SEED = 895404
FAMILY = len(RATES) * len(ENDPOINTS) * (len(ARMS) + 2)


def collect(archive=False):
    items = json.loads(SHEET.read_text())["rows"]
    list(complete(items))
    result = []
    for row in items:
        case = json.loads(paths(row)[0].read_text())
        verify_case(row, case, archive)
        result.append(case)
    return result


def estimate(rows):
    summaries = []
    comparisons = []
    timings = []
    for cap in RATES:
        seq = [x for x in rows if x["cap"] == cap]
        if len(seq) != 20:
            raise ValueError("Too few sources")
        w = draws([x["group"] for x in seq], SEED + cap)
        denom = w.sum(1)
        if not (denom == 20).all():
            raise ValueError("Broken quartet")
        scores = {}
        for key in ARMS:
            records = [x["outcomes"][key] for x in seq]
            err = sum(x["old"]["sse"] for x in records)
            center = sum(x["center"] for x in seq)
            shared = dict(
                cap=cap,
                method=key,
                rrse=100 * np.sqrt(err / center),
                pieces=320 * len(records),
                queries=2 * len(records),
            )
            timing = dict(**shared, peak=max(r["peak"] for r in records))
            for k in (
                "wall_s",
                "solve_s",
                "old_lex_s",
                "new_lex_s",
                "old_qa_s",
                "new_qa_s",
                "accepted",
                "changed",
                "trials",
                "backward",
                "old_disagreements",
                "new_disagreements",
            ):
                timing[k] = sum(x[k] for x in records)
            timing["exact_lifts"] = sum(x["after_sse"] == 0 for x in records)
            timings.append(timing)
            for head in ("old", "new"):
                row = dict(**shared, head=head)
                stats = {}
                for k in (
                    *ENDPOINTS,
                    "support",
                    "first_correct",
                    "lost",
                    "added",
                    "literal",
                ):
                    a = w @ np.asarray([x[head][k] for x in records], float)
                    row[k] = int(a[0])
                    if k in ENDPOINTS:
                        stats[k] = 100 * a / (denom * (320 if k == "correct" else 2))
                for j, label in enumerate(("negative", "positive")):
                    row["binding_" + label] = sum(
                        x[head]["binding"][j]["verified"] for x in records
                    )
                if row["binding_negative"] + row["binding_positive"] != row["binding_verified"]:
                    raise ValueError("Inconsistent binding total")
                summaries.append(row)
                scores[head + "_" + key] = stats
        for metric in ENDPOINTS:
            z = {k: v[metric] for k, v in scores.items()}
            for key in ARMS:
                comparisons.append(
                    dict(
                        cap=cap,
                        metric=metric,
                        contrast="repair",
                        **gain(z, "new_" + key, ["old_" + key], 1, FAMILY),
                    )
                )
            for head in ("old", "new"):
                rivals = [head + "_" + k for k in ARMS if k != "field"]
                comparisons.append(
                    dict(
                        cap=cap,
                        metric=metric,
                        contrast="direct",
                        **gain(z, head + "_field", rivals, 1, FAMILY),
                    )
                )
    if len(comparisons) != FAMILY:
        raise ValueError("Missing tests")
    return summaries, comparisons, timings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archived", action="store_true")
    args = parser.parse_args()
    rows = collect(args.archived)
    table, tests, times = estimate(rows)
    save_csv(ROOT / "state-summary.csv", table)
    save_csv(ROOT / "state-comparisons.csv", tests)
    save_csv(ROOT / "state-costs.csv", times)
    save_json(
        ROOT / "state-audit.json",
        dict(
            packets=len(rows) * len(ARMS),
            tests=FAMILY,
            seed=SEED,
            draws=10000,
            peak=max(x["peak"] for x in rows),
            changed=sum(t["changed"] for t in times),
            gained=sum(t["passes"] for t in tests if t["contrast"] == "repair"),
            wins=sum(t["passes"] for t in tests if t["contrast"] == "direct"),
        ),
    )
    print("verified", len(rows), len(tests), flush=True)


if __name__ == "__main__":
    main()
