"""Paired descriptive checks on the two development rates. No held receipts are used."""

import json

import numpy as np
from qa_report import draws, gain
from relation_design import MENU
from relation_development import MODES
from surface_fit import ROOT

from common import save_csv, save_json


def entries(cap):
    manifest = json.loads((ROOT / "relation-blocks.json").read_text())["dev"]["rows"]
    seq = []
    for i, raw in enumerate(manifest):
        path = ROOT / "relation-development" / f"{i:02}-{cap}.json"
        r = json.loads(path.read_text())
        assert (r["uid"], r["n"], r["cap"], r["i"]) == (raw["uid"], raw["n"], cap, i)
        assert set(r["outcomes"]) == set(MODES)
        for out in r["outcomes"].values():
            options = out["options"]
            assert len(options) == len(MENU[cap])
            assert out["choice"] == min(
                range(len(options)), key=lambda j: (options[j]["loss"], options[j]["nll"])
            )
            assert out["errors"] == len(set(out["sites"])) == options[out["choice"]]["errors"]
        seq.append(r)
    return seq


def aggregate(cap):
    seq = entries(cap)
    w = draws(np.arange(len(seq)), 67314 + cap)
    n = w @ np.array([t["n"] for t in seq])
    summary = []
    all_scores = {}
    for mode in MODES:
        obs = [t["outcomes"][mode] for t in seq]
        for j in [-1, *range(len(MENU[cap]))]:
            err = np.array([r["errors"] if j < 0 else r["options"][j]["errors"] for r in obs])
            key = mode if j < 0 else f"{mode}-{j}"
            score = 100.0 * (1.0 - w @ err / n)
            all_scores[key] = score
            summary.append(
                dict(
                    cap=cap,
                    policy=key,
                    n=int(n[0]),
                    correct=int(n[0] - err.sum()),
                    complete=int((err == 0).sum()),
                    pct=score[0],
                    choices=" ".join(map(str, [r["choice"] for r in obs])) if j < 0 else "",
                )
            )
    hits = []
    for label, rivals in [
        ("selected", [k for k in MODES if k != "field"]),
        ("all", [k for k in all_scores if not k.startswith("field")]),
        ("local", ["row", "prior"]),
        ("single", ["once", "single", "frozen"]),
    ]:
        check = gain(all_scores, "field", rivals, 1, 8)
        hits.append(dict(cap=cap, contrast=label, **check))
    time = sum(r["elapsed_s"] for r in seq)
    costs = dict(
        seconds=time,
        metaseconds=sum(r["meta_s"] for r in seq),
        prior_misses=sum(r["inverse_errors"] for r in seq),
        region_bytes=sum(r["outcomes"]["field"]["rate"]["regions"] for r in seq),
        total_bytes=cap * len(seq),
        sign_bits=sum(r["outcomes"]["field"]["rate"]["signs"] for r in seq),
        header_bytes=len(seq) * 32,
        by_method={m: sum(r["outcomes"][m]["fit_s"] for r in seq) for m in MODES},
    )
    return summary, hits, costs


def main():
    summary = []
    checks = []
    charges = {}
    for cap in MENU:
        a, b, c = aggregate(cap)
        summary.extend(a)
        checks.extend(b)
        charges[cap] = c
    save_csv(ROOT / "relation-development.csv", summary)
    save_csv(ROOT / "relation-development-checks.csv", checks)
    save_json(ROOT / "relation-development-cost.json", charges)
    for check in checks:
        print(check)


if __name__ == "__main__":
    main()
