"""Aggregate actual paid groups and add common proposal and preparation work once."""

import sys

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.forum_serve import ACCESS, ALL, FIXED, PEER, TITLE
from src.nano_order import NAMES

from .common import write
from .forum_counter import eligible
from .forum_index import ORDER, TEST

PRICE = ["seconds", "warm", "cold"]
SUM = [
    "n",
    "pairs",
    "opened",
    "titles",
    "tokens",
    "padded",
    "model_batches",
    "rounds",
    "price_s",
    "review_s",
    "allocation_s",
    "output_s",
    "response",
    "seconds",
    "sum_abs",
    "above_001",
    "above_01",
    "above_limit",
    "mask_changes",
    "order_changes",
    "winners",
    "offline",
    *NAMES,
]


def experiments(name):
    return pd.read_csv(RESULTS / (name + ".csv"))


def stages(prefix, phase):
    observed = experiments(prefix + "_groups")
    setup = experiments(prefix + "_setup").iloc[0]
    prep = experiments("forum_tape_test")
    fees = experiments("forum_index").query("view=='full'")
    startup = fees.groupby("method").load.first().sum()
    assert np.allclose(
        observed.price_s + observed.review_s + observed.allocation_s + observed.output_s,
        observed.seconds,
    )
    rows = []
    for (name, k), x in observed.groupby(["task", "method"]):
        if phase == "test" and k not in eligible(name):
            raise ValueError("Check scheduled assignments")
        indices = fees[fees.task == name]
        taped = prep[(prep.name == name) & ((prep.view == "full") | (k == TITLE))]
        if phase == "test":
            assert x.n.sum() == taped.queries.iloc[0] and x.offset.is_unique and x.n.max() <= 50
        total = x[SUM].sum().to_dict()
        for key in ["offline", *NAMES]:
            total[key] /= total["n"]
        t = setup.reader_s + startup
        if k in (*ACCESS, TITLE):
            t += setup.policy_s
        first = indices.build.sum() + taped.write_s.sum() + taped.open_s.sum() + taped.init_s.sum()
        warm = total["seconds"] + indices.search.sum()
        rows.append(
            dict(
                task=name,
                method=k,
                groups=len(x),
                **total,
                maximum=x.max_diff.max(),
                price=t,
                build=indices.build.sum(),
                index_bytes=indices.bytes.sum(),
                search=indices.search.sum(),
                tape_s=taped.write_s.sum(),
                tape_open_s=taped.open_s.sum(),
                tape_bytes=taped.bytes.sum(),
                initial=first,
                warm=warm,
                cold=first + warm,
                p95=np.quantile(x.seconds, 0.95),
            )
        )
    return observed, pd.DataFrame(rows)


def summarize(observed, compiled, keys, methods, title, strict):
    items = []
    times = {}
    eq = {}
    for k in methods:
        v = compiled[compiled.method == k].set_index("task").loc[list(keys)]
        n = v.n.sum()
        subset = observed[(observed.method == k) & observed.task.isin(keys)]
        record = dict(panel=title, method=k, tasks=len(v), queries=n, blocks=len(subset))
        for col in ["pairs", "opened", "titles", "tokens", "padded", "response"]:
            record[col] = v[col].sum() / n
        record.update(
            rounds=v.rounds.sum() / len(subset),
            p50=np.quantile(subset.seconds, 0.5),
            p95=np.quantile(subset.seconds, 0.95),
            per_request_ms=1000 * v.seconds.sum() / n,
            observed_max=v.maximum.max(),
            observed_mae=v.sum_abs.sum() / v.pairs.sum(),
        )
        for col in [
            "model_batches",
            "review_s",
            "allocation_s",
            "price_s",
            "output_s",
            "seconds",
            "above_001",
            "above_01",
            "above_limit",
            "mask_changes",
            "order_changes",
            "winners",
            "build",
            "index_bytes",
            "search",
            "tape_s",
            "tape_open_s",
            "tape_bytes",
            "initial",
            "warm",
            "cold",
        ]:
            record[col] = v[col].sum()
        record["setup"] = v.price.max()
        record["cold"] += record["setup"]
        for col in ["offline", *NAMES]:
            record[col] = v[col].mean()
        record["pooled"] = np.average(v.ndcg10, weights=v.n)
        if strict and record["queries"] != (13145 if title == "twelve" else 10901):
            raise AssertionError("Incomplete panel")
        items.append(record)
        times[k] = v
        eq[k] = record
    count = len(keys)
    weights = np.random.default_rng(929).multinomial(count, np.full(count, 1 / count), size=5000)
    comparisons = []
    for k in methods:
        for alt in methods:
            if k == alt:
                continue
            u, v = times[k], times[alt]
            d = (u.ndcg10 - v.ndcg10).to_numpy()
            low, high = np.quantile((weights @ d) / count, [0.025, 0.975])
            out = dict(
                panel=title,
                method=k,
                base=alt,
                ndcg10=u.ndcg10.mean(),
                control=v.ndcg10.mean(),
                diff=d.mean(),
                lo=low,
                hi=high,
            )
            for price in PRICE:
                a = weights @ u[price]
                b = weights @ v[price]
                if price == "cold":
                    a += eq[k]["setup"]
                    b += eq[alt]["setup"]
                lo, hi = np.quantile(b / a, [0.025, 0.975])
                out[price + "_speed"] = eq[alt][price] / eq[k][price]
                out[price + "_lo"] = lo
                out[price + "_hi"] = hi
            comparisons.append(out)
    return items, comparisons


def run(phase):
    prefix = "forum_live_" + phase
    data, p = stages(prefix, phase)
    p.to_csv(RESULTS / (prefix + "_tasks.csv"), index=False)
    options = (
        [(ORDER, (*FIXED, *PEER), "twelve"), (TEST, ALL, "nine")]
        if phase == "test"
        else [(ORDER[:1], ALL, "pilot")]
    )
    costs = []
    diffs = []
    for keys, methods, name in options:
        a, b = summarize(data, p, keys, methods, name, phase == "test")
        costs.extend(a)
        diffs.extend(b)
    write(prefix, costs)
    write(prefix + "_diff", diffs)
    for r in costs:
        print(
            r["panel"],
            r["method"],
            r["queries"],
            round(r["ndcg10"], 5),
            round(r["seconds"], 4),
            round(r["warm"], 4),
            round(r["cold"], 4),
            r["winners"],
            flush=True,
        )


if __name__ == "__main__":
    run(sys.argv[1])
