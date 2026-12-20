"""Development-only analysis. Would selection by re-lifted error rescue the field?"""

import argparse
from collections import Counter

import numpy as np
from qa_report import draws, gain
from scope_report import PRIMARY, counts, summary
from sketch_report import DIRECT, DYNAMICS, SEED, collect
from surface_fit import ROOT

from common import save_csv, save_json


def choose(out, keys):
    # This function gets only H-vs-state losses, never a question outcome.
    if not keys or not np.isfinite([out[k] for k in keys]).all():
        raise ValueError("Invalid losses")
    return min(keys, key=out.__getitem__)


def example(a, b, method, rival, j, head):
    return dict(
        i=a["i"],
        version=a["version"],
        method=method,
        rival=rival,
        question=j,
        head=head,
        field=b[method][head][j],
        direct=b[rival][head][j],
        field_miss=b[method]["failure"],
        direct_miss=b[rival]["failure"],
    )


def analyze(panel):
    results = []
    menus = dict(best_field=DYNAMICS, best_direct=DIRECT)
    counts_by_key = {key: Counter() for key in menus}
    walls = {key: Counter() for key in menus}
    sequential = {}
    for item in panel:
        for version, case in item["sides"].items():
            out = case["outcomes"]
            losses = {k: v["sse"] for k, v in out.items()}
            row = dict(i=case["i"], version=version)
            for name, keys in menus.items():
                k = choose(losses, keys)
                counts_by_key[name][k] += 1
                row[name] = k
                out[name] = out[k]
                # Conservative serial cost with each fully independent write followed by lift.
                walls[name].update(
                    write_s=sum(out[x]["write"]["write_s"] for x in keys),
                    trial_lift_s=sum(out[x]["solve_s"] for x in keys),
                    read_s=out[k]["read_s"],
                    wall_s=out[k]["wall_s"],
                )
            row["field_sse"] = out["best_field"]["sse"]
            row["direct_sse"] = out["best_direct"]["sse"]
            row["same_pieces"] = (
                out["best_field"]["lexical_digest"] == out["best_direct"]["lexical_digest"]
            )
            row["strict"] = int(row["field_sse"] < row["direct_sse"])
            results.append(row)
    for name, c in walls.items():
        sequential[name] = dict(**c, write_and_trial_s=c["write_s"] + c["trial_lift_s"])
    w = draws([x["group"] for x in panel], SEED)
    methods = (*DYNAMICS, *DIRECT, *menus)
    totals = []
    scores = {}
    for method in methods:
        scores[method], rec = summary([counts(item, method) for item in panel], w)
        totals.append(rec)
    checks = []
    rivals = (*DIRECT, "best_direct")
    for metric in PRIMARY:
        z = {k: score[metric] for k, score in scores.items()}
        sign = -1 if metric == "rrse" else 1
        checks.append(dict(metric=metric, **gain(z, "best_field", rivals, sign, len(PRIMARY))))
    cases = {}
    for method in (*DYNAMICS, "best_field"):
        for head in ("binding", "neural"):
            best = max(rivals, key=lambda k: scores[k][head + "_verified"][0])
            c = Counter(both=0, field_only=0, direct_only=0, neither=0, exclusive=0, negative=0)
            firsts = {}
            for item in panel:
                for case in item["sides"].values():
                    out = case["outcomes"]
                    for j in (0, 1):
                        f = out[method][head][j]["verified"]
                        r = out[best][head][j]["verified"]
                        c["negative"] += int(f and j == 0)
                        name = (
                            ("both" if r else "field_only")
                            if f
                            else ("direct_only" if r else "neither")
                        )
                        c[name] += 1
                        if name not in firsts:
                            firsts[name] = example(case, out, method, best, j, head)
                        if f and not any(out[k][head][j]["verified"] for k in DIRECT):
                            c["exclusive"] += 1
                            if "exclusive" not in firsts:
                                firsts["exclusive"] = example(case, out, method, best, j, head)
            cases[method + "_" + head] = dict(rival=best, counts=dict(c), examples=firsts)
    return (
        dict(
            selections={k: dict(v) for k, v in counts_by_key.items()},
            timing=sequential,
            items=results,
            agreement=cases,
        ),
        totals,
        checks,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archived", action="store_true")
    args = parser.parse_args()
    panel = collect(args.archived)
    audit, totals, checks = analyze(panel)
    save_json(ROOT / "sketch-selection.json", audit)
    save_csv(ROOT / "sketch-selection-summary.csv", totals)
    save_csv(ROOT / "sketch-selection-checks.csv", checks)
    print("verified", len(audit["items"]), len(totals), len(checks))


if __name__ == "__main__":
    main()
