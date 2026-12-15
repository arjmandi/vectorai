"""Frozen control-partition rule for timing and evaluation."""

import json

import pandas as pd

from src.data import OUT, RESULTS

from .common import write


def select(df, budget):
    if df.empty:
        raise ValueError("Check family")
    feasible = df[(df.reviewed > 0) & (df.fraction <= budget)]
    if not len(feasible):
        larger = df[df.fraction > budget]
        feasible = larger[larger.reviewed == larger.reviewed.min()]
    if not len(feasible):
        raise ValueError("No purchasable plan")
    ordered = feasible.sort_values(
        ["em", "f1", "reviewed", "questions", "price"],
        ascending=[False, False, True, True, True],
        kind="stable",
    )
    return ordered.iloc[0].to_dict()


def main():
    rows = []
    summary = {}
    for version in ("apr", "dec"):
        f = pd.read_csv(RESULTS / f"twowiki_bids_control_{version}_quick.csv")
        choice = {}
        for tag, cap in [("low", 0.025), ("primary", 0.10)]:
            plan = {}
            for policy in ("joint", "risk", "whole", "gain", "margin", "all_low"):
                r = select(f[f.method == policy], cap)
                rows.append(dict(release=version, allowance=cap, setting=tag, **r))
                plan[policy] = float(r["price"])
            choice[tag] = plan
        summary[version] = choice
    write("twowiki_selected", rows)
    (OUT / "twowiki.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(
        pd.DataFrame(rows)[["release", "setting", "method", "price", "fraction", "em", "f1"]]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
