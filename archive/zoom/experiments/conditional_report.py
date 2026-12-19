"""Selected policies and best hindsight mixtures, priced on the same arrival stream."""

import json
import sys

import numpy as np
import pandas as pd

from src.data import RESULTS

from .bid_eval import GROUPS, LEVELS, controls
from .bid_hull import compare
from .common import bootstrap, write
from .conditional_eval import RULES, SELECTION


def candidates(ref):
    for family in (*RULES, "any"):
        a = ref[family]
        for k in LEVELS:
            if k != 4 and family != "any":
                continue
            plan = a[str(k)]
            for name in {plan["best"], plan["exact"]}:
                others = {a["all"], a["free"], *plan.values()}
                if k == 4:
                    for m in RULES:
                        others.update((ref[m]["4"]["best"], ref[m]["all"], ref[m]["free"]))
                        suffix = name.split("/")[1]
                        others.update(
                            f"{m}/{option}"
                            for option in (
                                suffix,
                                "whole_one_4",
                                "count_two_4",
                                "price_one_4",
                                "rate_fixed_8",
                                "rank_one_4",
                                "fractional_one_4",
                                "base_every_32",
                            )
                        )
                    others.update(["full/base_strong_32", "full/base_none_0", "full/whole_one_4"])
                yield name, others


def contrast(frame, ref, original):
    log = []
    for group in GROUPS:
        tab = frame[frame.subset == group]
        lookup = {k: b.sort_values("book") for k, b in tab.groupby("method")}
        comparisons = set()
        for key, other in candidates(ref):
            if group != "primary" and not key.endswith("_4"):
                continue
            if group in ("primary", "hop4"):
                other.update(original)
            comparisons.update((key, alt) for alt in other if key != alt)
        for key, alt in sorted(comparisons):
            x, y = lookup[key], lookup[alt]
            np.testing.assert_array_equal(x[["book", "n"]], y[["book", "n"]])
            for metric in (
                ("complete", "fraction", "reward")
                if group == "primary"
                else ("complete", "fraction")
            ):
                estimate, lo, hi = bootstrap(
                    x[metric].to_numpy() - y[metric].to_numpy(),
                    np.where(x.book == 37, 35, x.book),
                    n=5000,
                )
                log.append(
                    dict(
                        subset=group,
                        method=key,
                        control=alt,
                        measure=metric,
                        n=int(x.n.sum()),
                        books=len(x),
                        mean=x[metric].mean(),
                        other=y[metric].mean(),
                        delta=estimate,
                        lo=lo,
                        hi=hi,
                    )
                )
    return log


def mixture(part, frame, config):
    q = frame[frame.subset == "primary"]
    f = frame[frame.subset == "denominator"]
    cost = f.pivot(index="book", columns="method", values="tokens")
    if part == "test":
        cost = cost.rename(index={37: 35}).groupby(level=0).sum()
    assert not cost.isna().any().any()
    assert cost.min(axis=1).max() == 0
    m = len(cost)
    ids = np.random.default_rng(315).integers(m, size=(5000, m))
    draws = np.vstack([np.ones(m), (ids[:, :, None] == np.arange(m)).sum(1)])
    answer = []
    stat = q[q["mode"].isin(["default", "none", "every", "strong", "fixed"])]
    for family in (*RULES, "any"):
        selection = config[family]
        pool = sorted(
            {selection[str(level)][k] for level in LEVELS for k in ("best", "simple", "exact")}
        )
        if family == "any":
            pool = sorted(
                set(pool) | {config[d]["4"][k] for d in RULES for k in ("best", "exact", "simple")}
            )
        keys = sorted(set(stat.method if family == "any" else stat[stat.design == family].method))
        for field in ("complete", "fraction", "reward"):
            value = q.pivot(index="book", columns="method", values=field)
            assert cost.index.equals(value.index) and not value.isna().any().any()
            for item in compare(cost, value, pool, keys, draws):
                answer.append(dict(pool=family, measure=field, **item))
    return answer


def run(part):
    config = json.loads(SELECTION.read_text())
    tag = f"conditional_{part}"
    current = pd.read_csv(RESULTS / f"{tag}_books.csv")
    orig = pd.read_csv(RESULTS / f"bid_{part}_books.csv")
    earlier = orig[
        (orig.design == "full")
        & (
            orig["mode"].isin(["fixed", "none", "every", "default", "strong"])
            | (orig.method == "full/whole_one_4")
        )
    ]
    table = pd.concat([current, earlier], ignore_index=True)
    fixed = controls(part)
    log = contrast(pd.concat([table, fixed], ignore_index=True), config, set(fixed.method))
    write(f"{tag}_diff", log)
    table = mixture(part, table, config)
    write(f"{tag}_hull", table)
    a = pd.DataFrame(table)
    print(a[(a.pool == "any") & a.method.str.endswith("_4")].round(5).to_string(index=False))


if __name__ == "__main__":
    run(sys.argv[1])
