"""Choose on development. Grade the sealed choices on test. Replay without source files."""

import argparse

import numpy as np

from src.clover import METHODS, Policy
from src.clover_choice import choose, trials
from src.clover_compare import paired
from src.clover_grade import METRICS, TALLY, aggregate, summaries, verify
from src.clover_store import records, reopen, write
from src.guten import check
from src.lilac import ANSWERS
from src.lilac_grade import evaluate
from src.tulip import ROOT, save
from src.velocity_store import check_seals


def policies(method, part):
    r = records(method + "_" + part + "_votes")
    return [
        Policy(
            **{
                k: int(t[k]) if k in ("paid", "prior", "graph", "setting") else t[k]
                for k in Policy.__dataclass_fields__
            }
        )
        for t in r
    ]


def get(method, part, mode):
    dest = ROOT / "results" / ("clover_" + method + "_" + part + "_passages.npz")
    ps = policies(method, part)
    if mode != "replay":
        from .lilac_inputs import dataset

        check_seals("LILAC-INPUT-CODE", "LILAC-INPUTS")
        p, y = reopen(method, part)
        check(ps == p)
        data = dataset(part)
        d = aggregate(data, y)
        # Compare with an independent, string-based grader on a deterministic subset.
        summary = summaries(ps, d, part)
        for h in range(4):
            items = sorted({0, len(ps) // 2, len(ps) - 1})
            v = {ps[j].name: [ANSWERS[i] for i in y[:, h, j]] for j in items}
            reports = evaluate(data, part, v)
            for j in items:
                b = summary[j * 4 + h]
                z = [r for r in reports if r["method"] == ps[j].name]
                for k in (*METRICS, *TALLY[:3], *TALLY[7:], "uncovered"):
                    check(sum(t[k] for t in z) == b[k], k)
        if mode == "export":
            save(dest, d)
    with np.load(dest) as z:
        report = dict(z)
    if mode != "replay":
        check(set(report) == set(d) and all(np.array_equal(d[key], report[key]) for key in d))
    verify(report)
    check(int(report["count"].sum(axis=0)[0]) == (7240 if part == "test" else 1110))
    check(len(report["count"]) == (700 if part == "test" else 115))
    return ps, report


def run(method, part, mode):
    check_seals(
        "CLOVER-PLAN",
        "CLOVER-CORE",
        "CLOVER-STORE",
        "CLOVER-GRADE-CORE",
        "CLOVER-GRADE-CODE",
        "CLOVER-" + method.upper() + "-" + part.upper() + "-VOTES",
        method.upper() + "-FIT-PLAN",
        "LILAC-GRADE-CODE",
    )
    key = method + "_" + part
    export = mode == "export"
    if part == "test":
        check_seals(
            "CLOVER-" + method.upper() + "-CHOICE", "CLOVER-" + method.upper() + "-DEV-VOTES"
        )
    ps, d = get(method, part, mode)
    out = summaries(ps, d, part)
    write(key + "_summary", out, export)
    print("counts", method, part, len(ps), len(out), flush=True)
    if part == "dev":
        winners = choose(ps, d)
        trials(ps, winners)
        write(method + "_choice", winners, export)
        for t in winners:
            print(
                t["group"], t["name"], round(t["available"], 4), round(t["accuracy"], 4), flush=True
            )
    else:
        check(policies(method, "dev") == ps)
        winners = records(method + "_choice")
        comparison = paired(ps, d, winners)
        write(method + "_paired", comparison, export)
        print("draws", len(comparison), flush=True)
    print("verified", method, part, mode, len(winners), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("method", choices=METHODS)
    p.add_argument("part", choices=("dev", "test"))
    p.add_argument("mode", choices=("export", "verify", "replay"))
    args = p.parse_args()
    run(args.method, args.part, args.mode)
