"""Paired source-level inference for a seen diagnostic. Do not rank incomplete rows."""

import argparse
import json
from time import perf_counter as clock

from qa_report import draws, gain
from scope_report import PRIMARY, counts, summary
from scope_sources import VERSIONS
from sketch_build import ARMS, CAP, SPEC
from sketch_run import filename, read_sheet, verify_case
from surface_fit import ROOT

from common import save_csv, save_json

DYNAMICS = tuple(k for k in ARMS if k.endswith("_field"))
DIRECT = tuple(k for k in ARMS if k not in DYNAMICS)
SEED = 512953
TESTS = len(PRIMARY) * (2 * len(DYNAMICS) + 2)


def collect(archive=False):
    rec = read_sheet()
    items = {}
    for source in rec:
        row = json.loads(filename(source).read_text())
        verify_case(source, row, not archive)
        for key in ARMS:
            outcome = row["outcomes"][key]
            outcome["write"] = source["records"][key]
            if outcome["n"] != 320 or len(outcome["neural"]) != 2:
                raise ValueError("Missing answer")
        items[row["i"], row["version"]] = dict(
            **row, energy=source["energy"], center=source["center"]
        )
    out = []
    for i in range(5):
        sides = {v: items[i, v] for v in VERSIONS}
        groups = {s["group"] for s in sides.values()}
        if len(groups) != 1:
            raise ValueError("Mismatched variants")
        out.append(dict(i=i, sides=sides, group=next(iter(groups))))
    return out


def costs(rows, key):
    out = [s["outcomes"][key] for item in rows for s in item["sides"].values()]
    rates = [x["write"]["rate"] for x in out]
    counts = {
        k: sum(r[k] for r in rates)
        for k in ("header", "regions", "angles", "contextual", "rounding", "padding")
    }
    if (
        8 * (counts["header"] + counts["regions"] + counts["padding"])
        + counts["angles"]
        + counts["contextual"]
        + counts["rounding"]
        != CAP * len(out) * 8
    ):
        raise ValueError("Budget discrepancy")
    return dict(
        method=key,
        bytes=CAP * len(out),
        **counts,
        write_s=sum(x["write"]["write_s"] for x in out),
        **{
            k: sum(x[k] for x in out)
            for k in ("wall_s", "read_s", "solve_s", "lex_s", "bind_s", "qa_s", "backward", "calls")
        },
        peak=max(x["peak"] for x in out),
        feasible=sum(x["feasible"] == 1 for x in out),
    )


def analyze(seq):
    w = draws([x["group"] for x in seq], SEED)
    scores = {}
    table = []
    details = []
    for key in ARMS:
        a = [counts(item, key) for item in seq]
        details.extend(a)
        scores[key], record = summary(a, w)
        table.append(record)
    checks = []
    for metric in PRIMARY:
        z = {k: score[metric] for k, score in scores.items()}
        sign = -1 if metric == "rrse" else 1
        for key in DYNAMICS:
            for label, rivals in [
                ("best", DIRECT),
                ("matched", [k for k in DIRECT if k.split("_")[0] == key.split("_")[0]]),
            ]:
                checks.append(
                    dict(metric=metric, contrast=label, **gain(z, key, rivals, sign, TESTS))
                )
            if key != "base_field":
                checks.append(
                    dict(
                        metric=metric,
                        contrast="old_field",
                        **gain(z, key, ["base_field"], sign, TESTS),
                    )
                )
    if len(checks) != TESTS:
        raise ValueError("Wrong family")
    return table, details, checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archived", action="store_true")
    args = parser.parse_args()
    start = clock()
    seq = collect(args.archived)
    table, details, checks = analyze(seq)
    cost = [costs(seq, k) for k in ARMS]
    audit = dict(
        packets=len(ARMS) * len(VERSIONS) * len(seq),
        cap=CAP,
        groups=len({x["group"] for x in seq}),
        versions=len(seq) * len(VERSIONS),
        seed=SEED,
        draws=10000,
        tests=TESTS,
        passed={
            m: sum(r["passes"] for r in checks if r["method"] == m and r["contrast"] == "best")
            for m in DYNAMICS
        },
        writer_peak=json.loads(SPEC.read_text())["peak"],
        grader_peak=max(s["grader_peak"] for x in seq for s in x["sides"].values()),
        analysis_s=clock() - start,
    )
    save_json(ROOT / "sketch-audit.json", audit)
    for k, data in (
        ("costs", cost),
        ("summary", table),
        ("sources", details),
        ("comparisons", checks),
    ):
        save_csv(ROOT / f"sketch-{k}.csv", data)
    print(audit, flush=True)


if __name__ == "__main__":
    main()
