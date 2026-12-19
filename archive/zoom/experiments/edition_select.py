"""Choose on held-out calibration folds, without evaluating any new test responses."""

import json

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.edition_review import DEPTHS, RULES, priority

from .common import write
from .dictionary_choice import MODES, PRICES, Evaluation, summarize
from .edition_fit import HOME, load, restore
from .hop_data import titles

DECISION = HOME / "fixed.json"
ANCHORS = tuple(int(i) for i in DEPTHS[1:7])
DIM = ("p8", "p32", "w1024")


def book(j, smoke=False):
    if j not in titles("val"):
        raise ValueError("Validation only")
    d = restore(j % 4)
    s, z, ids = load(j)
    p = Evaluation(j)
    p.assign(ids)
    assert np.array_equal(p.cost, s.words)
    rows = []
    for depth in DEPTHS[:3] if smoke else DEPTHS:
        bill = np.full(len(z), depth, "i")
        for rule in RULES if depth else ["blend"]:
            u = d.adjust(s, z, bill, rule)
            for price in (*PRICES, "discount"):
                pr = priority(u, s.words, price)
                info = p.primary(u, pr)
                for mode in MODES:
                    val = p.development(pr, mode)
                    info.update(
                        {
                            f"{mode}_{key}": val[key]
                            for key in ("complete", "fraction", "reward", "words")
                        }
                    )
                rows.append(
                    dict(
                        book=j,
                        depth=depth,
                        rule=rule,
                        price=str(price),
                        tokens=s.tokens[:, :depth].sum(),
                        questions=len(z),
                        **info,
                    )
                )
    print(j, len(rows), flush=True)
    return rows


def compact(v):
    return dict(rule=v.rule, price=str(v.price))


def summary(rows):
    x = pd.DataFrame(rows)
    a = x.drop(columns="book").groupby(["depth", "rule", "price"], as_index=False).mean()
    z = summarize(a)
    report = []
    picked = {}
    for objective in ("three", "views"):

        def rank(y, col=objective):
            return y.sort_values(
                [col, "rule", "price"], ascending=[False, True, True], kind="stable"
            )

        fixed = rank(z).drop_duplicates("depth").sort_values("depth")
        pooled = (
            z[z.depth.isin(ANCHORS)]
            .drop(columns="depth")
            .groupby(["rule", "price"], as_index=False)
            .mean()
        )
        rules = rank(pooled).drop_duplicates("rule")
        main = compact(rules.iloc[0])
        plan = {
            "pooled": main,
            "rules": {t.rule: compact(t) for t in rules.itertuples()},
            "fixed": {str(t.depth): compact(t) for t in fixed.itertuples()},
        }
        if objective == "three":
            r = pd.read_csv(RESULTS / "guide_val.csv")
            b = r[(r.subset == "primary") & (r.method == "full")].iloc[0]
            eligible = fixed.loc[
                (fixed[list(DIM)] >= b[list(DIM)].astype(float) - 0.01).all(axis=1)
            ]
            plan["screen"] = int(eligible.depth.iloc[0]) if len(eligible) else None
            plan["best"] = int(rank(fixed).depth.iloc[0])
        picked[objective] = plan
        report.extend(
            dict(criterion=objective, family="fixed", **rec) for rec in fixed.to_dict("records")
        )
        report.extend(
            dict(criterion=objective, family="pooled", depth=-1, **rec)
            for rec in rules.to_dict("records")
        )
        print(objective, main, plan.get("screen"), flush=True)
        print(
            fixed[
                [
                    "depth",
                    "rule",
                    "price",
                    *DIM,
                    "three",
                    "single_complete",
                    "nested_complete",
                    "views",
                ]
            ]
            .round(5)
            .to_string(index=False),
            flush=True,
        )
    return picked, report, z


def run():
    rows = []
    for j in titles("val"):
        rows.extend(book(j))
    picked, report, a = summary(rows)
    write("edition_select_books", rows)
    write("edition_select", a.to_dict("records"))
    write("edition_selection", report)
    DECISION.write_text(json.dumps(picked, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    run()
