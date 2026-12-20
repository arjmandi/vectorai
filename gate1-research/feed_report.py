"""Paired physical prices. Recompute the best rival in every source draw."""

import argparse
import json
from collections import Counter

import numpy as np
from feed_price import SPEC, read_spec
from feed_verify import check, path
from feed_wire import DIRECT, FIELDS, PROGRAMS
from qa_report import draws, gain
from surface_fit import ROOT

from common import digest, save_csv, save_json, verify

SEED = 782253
METRICS = ("bits", "cap", "worst", "within_416", "within_448", "exact")
FIELD = "restart_force"
COMPETITIONS = (
    ("old", FIELD, ("reset_force", "restart_phase_force")),
    ("fixed", FIELD, DIRECT),
    ("selected", FIELD, (*DIRECT, "direct_choice")),
    ("both_select", "field_choice", (*DIRECT, "direct_choice")),
)


def select(item, choices):
    def rank(name):
        r = item["records"][name]
        return r["bytes"], r["rate"]["exact_bits"]

    return min(choices, key=rank)


def calculate(data, reads):
    if (
        len(data) != len(reads)
        or len(data) != 20
        or len(set((x["i"], x["version"]) for x in data)) != 20
    ):
        raise ValueError("Incomplete panel")
    w = draws([x["i"] for x in data], SEED)
    methods = {g: (g,) for g in PROGRAMS}
    methods.update(direct_choice=DIRECT, field_choice=FIELDS)
    scores = {k: {} for k in METRICS}
    details = []
    summary = []
    for name, pool in methods.items():
        modes = [select(x, pool) for x in data]
        wr = [x["records"][m] for x, m in zip(data, modes, strict=True)]
        rr = [x["outcomes"][m] for x, m in zip(reads, modes, strict=True)]
        for x, m, r, y in zip(data, modes, wr, rr, strict=True):
            details.append(
                dict(
                    i=x["i"],
                    version=x["version"],
                    method=name,
                    program=m,
                    **{"cap": r["bytes"]},
                    **r["rate"],
                    exact=y["exact"],
                    write_s=sum(x["records"][g]["seconds"] for g in pool),
                    read_s=y["decode_s"] + y["lift_s"],
                )
            )

        cap = np.array([r["bytes"] for r in wr], float)
        cost = np.array([r["rate"]["exact_bits"] for r in wr], float)
        exact = np.array([r["exact"] for r in rr])
        for k, raw, scale in (
            ("cap", cap, 1),
            ("bits", cost, 1),
            ("within_416", cap <= 416, 100),
            ("within_448", cap <= 448, 100),
            ("exact", exact, 100),
        ):
            scores[k][name] = scale * (w @ raw.astype(float)) / w.sum(1)
        scores["worst"][name] = np.where(w > 0, cap[None, :], 0).max(1)
        summary.append(
            dict(
                method=name,
                versions=len(wr),
                **{k: scores[k][name][0] for k in METRICS},
                total=int(cap.sum()),
                min_cap=int(cap.min()),
                full_416=int((cap <= 416).sum()),
                full_448=int((cap <= 448).sum()),
                full_448_old_header=int((cap <= 428).sum()),
                states=int(exact.sum()),
                headers=sum(r["rate"]["header"] for r in wr),
                regions=sum(r["rate"]["regions"] for r in wr),
                interval=sum(r["rate"]["interval"] for r in wr),
                signs=sum(r["rate"]["signs"] for r in wr),
                write_s=sum(x["records"][g]["seconds"] for x in data for g in pool),
                read_s=sum(y["decode_s"] + y["lift_s"] for y in rr),
                wall_s=sum(y["wall_s"] for y in rr),
                peak=max(y["peak"] for y in rr),
            )
        )
    tests = []
    for title, arm, pool in COMPETITIONS:
        for metric in METRICS:
            sign = -1 if metric in ("bits", "cap", "worst") else 1
            tests.append(
                dict(
                    menu=title,
                    metric=metric,
                    **gain(scores[metric], arm, pool, sign, len(COMPETITIONS) * len(METRICS)),
                )
            )
    return details, summary, tests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archived", action="store_true")
    args = parser.parse_args()
    w = read_spec(args.archived)
    r = json.loads((ROOT / "feed-verified.json").read_text())
    if r["source"] != digest(SPEC):
        raise ValueError("Changed writer")
    reads = []
    for x, v in zip(w["rows"], r["rows"], strict=True):
        p = path(x)
        if p.name != v["path"]:
            raise ValueError("Altered path")
        row = json.loads(verify(p, v["sha256"]).read_text())
        check(x, row)
        reads.append(row)
    data, summary, tests = calculate(w["rows"], reads)
    save_csv(ROOT / "feed-details.csv", data)
    save_csv(ROOT / "feed-prices.csv", summary)
    save_csv(ROOT / "feed-comparisons.csv", tests)
    out = dict(
        versions=len(reads),
        packets=len(reads) * len(PROGRAMS),
        all_signs=True,
        draws=10000,
        seed=SEED,
        source=r["source"],
        writer_peak=w["peak"],
        reader_peak=max(x["peak"] for x in summary),
        accounting_peak=r["worker_parent_peak"],
        comparisons=len(tests),
        state_matches=sum(x["exact"] for x in data if x["method"] in PROGRAMS),
        choices={
            key: dict(Counter(x["program"] for x in data if x["method"] == key))
            for key in ("direct_choice", "field_choice")
        },
    )
    save_json(ROOT / "feed-audit.json", out)
    print("verified", out["packets"], out["comparisons"])


if __name__ == "__main__":
    main()
