"""Replay and matched price of single-pass or partially conditional encoders."""

import sys
from itertools import product

import numpy as np
import pandas as pd

from src.data import RESULTS

from .adapter_fit import SAVE
from .adapter_live import SUITE, stage
from .common import write
from .library_report import Evaluation, extract
from .library_times import COST, FIELDS, setup
from .race_panel import CAPS


def price(info, ledger, tag):
    name, mode = tag.rsplit("_", 1)
    cost, size = setup(info, ledger, "cheap" if name == "static" else "count")
    maps = []
    if mode != "original":
        cost += info.native
    if name in ("chosen", "middle"):
        cost += info.pricing
        maps.extend(p.name for p in SAVE.glob("call.*"))
    if name in ("sse_best", "raw_best", "bge_best", "raw_flow"):
        kind, law = name.split("_")
        cost += info.projection
        maps.extend([f"{kind}_{v}_{law}.npz" for v in ("bge", "raw") if v != kind])
    shared = sum((SAVE / key).stat().st_size for key in maps)
    return cost, size, shared


def compare(name, block, table):
    means = table.set_index("method")
    ordered = block.pivot(index="offset", columns="method", values="total")
    if ordered.isna().any().any():
        raise ValueError("Missing comparisons")
    count = block.groupby("offset").n.first().to_numpy()
    a = np.random.default_rng(128443).multinomial(
        len(count), np.full(len(count), 1 / len(count)), 5000
    )
    seconds = pd.DataFrame(
        (a @ ordered.to_numpy()) * (count.sum() / (a @ count))[:, None], columns=ordered.columns
    )
    rows = []
    for k, j in product(ordered.columns, repeat=2):
        if k == j:
            continue
        x = means.loc[k]
        y = means.loc[j]
        ratio = seconds[j] / seconds[k]
        cold = (seconds[j] + y.prep) / (seconds[k] + x.prep)
        u, v = np.quantile(ratio, [0.025, 0.975])
        w, z = np.quantile(cold, [0.025, 0.975])
        rows.append(
            dict(
                method=k,
                base=j,
                n=count.sum(),
                blocks=len(count),
                speed=y.total / x.total,
                lo=u,
                hi=v,
                cold=y.initial / x.initial,
                cold_lo=w,
                cold_hi=z,
                eligible=x.allowed,
                other=y.allowed,
            )
        )
    write(name + "_ratio", rows)


def inspect(phase):
    part = stage(phase)
    name = "adapter_live_" + phase
    data = pd.read_csv(RESULTS / (name + "_blocks.csv"))
    assert not data.duplicated(["offset", "method"]).any()
    assert set(data.method) == set(SUITE)
    assert (data.groupby("offset").method.nunique() == len(SUITE)).all()
    m = pd.read_csv(RESULTS / f"library_fit_books_{part}.csv").sum(numeric_only=True)
    s = pd.read_csv(RESULTS / (name + "_setup.csv")).iloc[0]
    truth = Evaluation(part)
    n = data[data.method == SUITE[0]].n.sum()
    keep = truth.book.groups["primary"][:n]
    if phase == "test" and n != len(truth.book.need):
        raise ValueError("Expected complete test run")
    bills = []
    raw = {}
    with np.load(RESULTS / (name + "_predictions.npz")) as f:
        for tag in SUITE:
            v = {k: f[tag + "_" + str(k)] for k in (8, 32)}
            if phase == "test":
                truth.evaluate(tag, v)
            row = data[data.method == tag]
            assert n == len(v[8]) == row.n.sum()
            d = row[[*COST, "raw", "prefix", "tokens"]].sum().to_dict()
            for k in (8, 32):
                assert np.all(v[k] >= 0) and np.all(v[k] < len(truth.book.words))
                ids = np.zeros((len(truth.book.need), k), "i")
                ids[:] = np.arange(k)
                ids[:n] = v[k]
                y = truth.book.share(ids)[:n][keep]
                d[f"complete{k}"] = np.mean(y == 1.0)
                d[f"coverage{k}"] = np.mean(y)
            raw[tag] = v
            prep, size, shared = price(s, m, tag)
            d.update(
                method=tag,
                prep=prep,
                indexed=size,
                extra=shared,
                n=n,
                eligible=keep.sum(),
                ms=1000 * d["total"] / n,
                p95=1000 * np.quantile(row.total / row.n, 0.95),
                initial=prep + d["total"],
            )
            bills.append(d)
    if phase == "test":
        truth.finish(
            name,
            "raw_best_fast",
            extra=("raw_copy_fast", "static_fast", "chosen_fast", "count_original", "dual_fast"),
        )
    matched = []
    for tag in SUITE:
        a = raw[tag]
        role = tag.rsplit("_", 1)[0]
        ref = role + "_original" if role + "_original" in raw else role + "_same"
        b = raw[ref]
        output = 0
        changed = 0
        s0, s1 = extract(a[32], truth.book.words), extract(b[32], truth.book.words)
        for t in s0:
            for j, _ in enumerate(CAPS[t][0]):
                diff = np.array(
                    [
                        not np.array_equal(x[z], y[w])
                        for x, z, y, w in zip(a[32], s0[t][:, j], b[32], s1[t][:, j], strict=True)
                    ]
                )
                output += diff.sum()
                changed = changed | diff
        matched.append(
            dict(
                method=tag,
                base=ref,
                n=n,
                top8=(a[8] != b[8]).any(1).sum(),
                top32=(a[32] != b[32]).any(1).sum(),
                sets8=(np.sort(a[8], axis=1) != np.sort(b[8], axis=1)).any(1).sum(),
                sets32=(np.sort(a[32], axis=1) != np.sort(b[32], axis=1)).any(1).sum(),
                extractions=n * 5,
                changed=output,
                questions=changed.sum(),
            )
        )
    write(name + "_check", matched)
    frame = pd.DataFrame(bills)
    for k, ref in (("loss", "count_original"), ("other", "dual_original")):
        target = frame[frame.method == ref][list(FIELDS)].iloc[0]
        frame[k] = (target - frame[list(FIELDS)]).max(axis=1).clip(lower=0.0)
    frame["allowed"] = frame[["loss", "other"]].max(axis=1) <= 0.01 + 1e-12
    write(name, frame.to_dict("records"))
    compare(name, data, frame)
    print(
        frame.sort_values("total")[
            ["method", "total", "queries", "search", "complete8", "complete32", "loss", "allowed"]
        ]
        .round(5)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("smoke", "pilot", "test")
        inspect(job)
