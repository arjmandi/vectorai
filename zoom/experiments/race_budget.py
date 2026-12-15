"""Price the frozen policy against all fixed depths and against sparse, outcome-aware frontiers."""

import argparse
import json
from time import perf_counter as clock

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.frontier import upper
from src.review_policy import AFFORD, Models
from src.review_spend import DEPTH

from .allot_hull import count, group
from .common import write
from .hop_data import titles
from .race_data import HOME
from .race_merge import FAMILIES, PLAN, TRIALS
from .race_panel import MEASURES, READERS, summarize
from .race_purchase import POLICY, bundle, buy, decisions, examples
from .race_result import controls

KEYS = ("complete", "fraction", "reward")
DECISIONS = (
    "selected",
    "simple",
    "learned",
    "soft",
    "hard",
    "blend",
    "one",
    "two",
    "oracle",
    "uncertain",
    "constant",
)


def tag(role, divisor):
    return f"price_{divisor}_{role}"


def static(part):
    scores = pd.read_csv(RESULTS / f"race_reader_{part}_books.csv")
    work = pd.read_csv(RESULTS / f"race_reader_{part}_work.csv")
    return scores, work


def contrast(mode, subset, cap):
    if mode not in TRIALS:
        return
    for d in AFFORD:
        q = tag("selected", d)
        for b in (
            "selected_0",
            "selected_8",
            "selected_16",
            "selected_24",
            "selected_32",
            "selected_96",
            "selected_initial",
            "prior_selected",
            "prior_integral",
            *READERS,
            *(tag(t, d) for t in DECISIONS[1:]),
        ):
            yield q, b
        if cap == 0 and subset == "primary":
            for k in ("one", "two", "soft", "hard", "learned"):
                yield tag(k, d), tag("simple", d)
            yield tag("two", d), tag("one", d)
            yield tag("soft", d), tag("hard", d)


def compute():
    plan = json.loads(PLAN.read_bytes())["selected"]
    cfg = json.loads(POLICY.read_bytes())
    cfg.update(oracle="oracle", uncertain="uncertain-one", constant="mean_annotation-one")
    names = sorted(set(cfg.values()))
    models = Models.load(HOME)
    rows = []
    blocks = []
    calls = []
    times = []
    for j in titles("test"):
        d, tokens, post = bundle(j, plan)
        t = clock()
        out, choices = examples(d, plan, tokens, post)
        base = clock() - t
        for method, (values, later) in decisions(out, models, names):
            for divisor in AFFORD:
                ids, first, log = buy(out["fees"], values, later, divisor)
                assert np.all(ids >= first)
                for k, v in cfg.items():
                    if v != method:
                        continue
                    key = tag(k, divisor)
                    blocks.extend(dict(book=j, method=key, rule=v, **b) for b in log)
                    for i, (a, b) in enumerate(zip(first, ids, strict=True)):
                        calls.append(
                            dict(
                                book=j,
                                index=i,
                                method=key,
                                first=int(DEPTH[a]),
                                width=int(DEPTH[b]),
                                tokens=out["fees"][i, b],
                            )
                        )
                    for contract in TRIALS:
                        mask = choices[contract][np.arange(d.n), ids]
                        rows.extend(d.grade(mask, contract, key))
        times.append(dict(book=j, n=d.n, base=base, seconds=clock() - t))
        print(j, len(rows), len(blocks), round(clock() - t, 3), flush=True)
    name = "race_budget_test"
    write(name + "_blocks", blocks)
    write(name + "_calls", calls)
    write(name + "_timer", times)
    combined = pd.DataFrame(blocks)
    if (combined.limit < combined.tokens).any():
        raise ValueError("Exceeded allowance")
    aggregated = combined.groupby(["book", "method"], as_index=False)[
        [
            "n",
            "tokens",
            "limit",
            "pairs",
            "full",
            "skip",
            "initial",
            "second",
            "waves",
            "examined",
            "seconds",
        ]
    ].sum()
    assert len(aggregated) == 20 * len(DECISIONS) * len(AFFORD)
    assert (aggregated.groupby("method").n.sum() == 1953).all()
    write(name + "_work", aggregated.to_dict("records"))
    summary = (
        aggregated.drop(columns="book").groupby("method", as_index=False).sum(numeric_only=True)
    )
    summary["share"] = summary.tokens / summary.full
    summary["average"] = summary.pairs / summary.n
    summary["unused"] = summary.limit - summary.tokens
    write(name + "_effort", summary.to_dict("records"))
    other = static("test")[0]
    x = summarize(rows, name, contrast, [other, *controls("test")])
    print(
        x[
            (x.subset == "primary")
            & (x.cap == 0)
            & x.method.isin(
                [tag(v, 4) for v in DECISIONS] + ["selected_96", "selected_0", "full_large"]
            )
        ]
        .round(5)
        .to_string(index=False),
        flush=True,
    )


def matched(a, t, plans, tar, price, w, counted, methods, keys, metric, unit):
    y = a[metric].loc[:, keys].to_numpy()
    b = a[metric].loc[:, methods].to_numpy()
    c = t[unit].loc[:, keys].to_numpy()
    q = t[unit].loc[:, methods].to_numpy()
    # Quality weights books. Cost bills each request, including the cost-only book.
    target = (w @ q) / (w @ counted)[:, None]
    actual = (w @ b) / w.sum(1, keepdims=True)
    fee = (w @ c) / (w @ counted)[:, None]
    baseline = (w @ y) / w.sum(1, keepdims=True)
    optimum = upper(fee, baseline, target)
    d = actual - optimum.value
    z = len(counted)
    low, high = np.quantile(d[1 + z :], [0.025, 0.975], axis=0)
    for i, method in enumerate(methods):
        left, right, alpha = optimum.left[0, i], optimum.right[0, i], optimum.weight[0, i]
        u = fee[0, left] * (1 - alpha) + fee[0, right] * alpha
        # Native frontier reports the mixing weight of the right endpoint.
        if u > target[0, i] + 1.0e-6:
            raise ArithmeticError("Comparator overspent")
        yield dict(
            mode=plans,
            group=tar,
            control=price,
            unit=unit,
            metric=metric,
            method=method,
            alternatives=len(keys),
            cost=target[0, i],
            mixed=u,
            actual=actual[0, i],
            static=optimum.value[0, i],
            difference=d[0, i],
            low=low[i],
            high=high[i],
            removed_low=d[1 : 1 + z, i].min(),
            removed_high=d[1 : 1 + z, i].max(),
            left=keys[left],
            right=keys[right],
            right_weight=alpha,
        )


def hull():
    a, b = static("test")
    scores = pd.concat([a, pd.read_csv(RESULTS / "race_budget_test_books.csv")], ignore_index=True)
    work = pd.concat([b, pd.read_csv(RESULTS / "race_budget_test_work.csv")], ignore_index=True)
    work["title"] = work.book.map(group)
    totals = work.groupby(["title", "method"])[["n", "tokens", "pairs"]].sum().unstack()
    reader = sorted(b.method.unique())
    primary = sorted([m for m in reader if m.startswith("selected_")])
    extended = sorted([m for m in reader if m.split("_")[0] in FAMILIES])
    methods = [tag(k, d) for k in DECISIONS for d in AFFORD]
    result = []
    for mode in TRIALS:
        for subset in ["primary", "hop4"]:
            perf = scores[(scores["mode"] == mode) & (scores.subset == subset) & (scores.cap == 0)]
            tbl = perf.pivot(index="book", columns="method", values=list(MEASURES))
            if tbl.isna().any().any() or not tbl.index.equals(totals.index):
                raise ValueError("Unmatched cohort or missing title")
            n = totals["n"].iloc[:, 0].to_numpy()
            if np.any(totals["n"].to_numpy() != n[:, None]):
                raise ArithmeticError("Unequal request billing")
            w = count(len(n), 5000)
            for name, ctrl in [("same", primary), ("all", extended)]:
                for unit in ["tokens", "pairs"]:
                    for metric in KEYS:
                        result.extend(
                            matched(
                                tbl,
                                totals,
                                mode,
                                subset,
                                name,
                                w,
                                n,
                                methods,
                                ctrl,
                                metric,
                                unit,
                            )
                        )
    write("race_budget_frontier", result)
    p = pd.DataFrame(result)
    print(
        p[
            (p.unit == "tokens")
            & (p.group == "primary")
            & (p.control == "all")
            & (p.method == "price_4_selected")
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["test", "hull"])
    if p.parse_args().task == "test":
        compute()
    else:
        hull()
