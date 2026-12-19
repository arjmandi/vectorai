"""Whole-edition evidence recovery and exact reveal costs for two declared endpoints."""

import json
import sys
import time

import numpy as np
import pandas as pd

from src.data import OUT
from src.price_path import quantize
from src.whole_rank import box, intercept

from .common import bootstrap, write
from .hop_data import titles
from .hop_eval import Evidence
from .volume_data import BASE, full, gold
from .whole_fit import path

CAPS = (0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32)
SIZES = (1, 3, 5, 8, 16, 32, 64, 128, 512)
CHECK = ("p8", "p32", "w1024")
BEST = OUT / "whole_choice.json"
FIXED = (8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048)


def panel(j):
    with np.load(path(j)) as f:
        return dict(f)


def order(a):
    return np.argsort(-a, axis=1, kind="stable")


def gather(x, idx):
    return np.take_along_axis(x, idx, axis=1)


def required(top, actual, upper, known, k):
    cut = top[:, k - 1 : k]
    value = gather(actual, cut)
    return ~known & ((upper > value) | ((upper == value) & (np.arange(actual.shape[1]) <= cut)))


def parts(masks, k):
    i = np.arange(masks.shape[0])
    return np.bitwise_count(masks[i, np.maximum(0, k - 1)]) * (np.asarray(k) > 0)


def measures(d, idx, discount, lengths, paid, sizes, short=False):
    a = idx[:, :512]
    b = discount[:, :32]
    i = np.arange(d.n)
    r = d.rows[d.evid]
    address = d.addr
    # A bit for each required paragraph. One paragraph may have multiple valid positions.
    mask = np.zeros((len(i), len(lengths)), dtype=np.uint8)
    bit = d.evid - np.r_[0, d.needed.cumsum()[:-1]][r]
    np.bitwise_or.at(mask, (r, address), np.left_shift(1, bit).astype("u1"))
    p = np.bitwise_or.accumulate(gather(mask, a), axis=1)
    q = np.bitwise_or.accumulate(gather(mask, b), axis=1)
    words = lengths[b].cumsum(1)
    shown = (words <= 1024).sum(1)
    used = words[i, np.maximum(0, shown - 1)] * (shown > 0)
    out = {}
    for k in SIZES:
        if k <= a.shape[1]:
            out[f"p{k}"] = parts(p, k) == d.needed
        elif not short:
            raise ValueError("Incomplete panel")
    late = parts(p, 8)
    out["any8"] = late > 0
    out["fraction8"] = late / d.needed
    out["words8"] = lengths[a[:, :8]].sum(1)
    out["w1024"] = parts(q, shown) == d.needed
    out["shown"] = shown
    out["words"] = used
    out["reads"] = paid.sum(1)
    out["tokens"] = (paid * sizes).sum(1)
    out["possible"] = np.full(d.n, len(lengths))
    out["available"] = np.full(d.n, sizes.sum())
    return out


def evaluate(j, stage):
    data = panel(j)
    x, y = full(j), gold(j)
    d = Evidence(x, y)
    sizes = data["sizes"]
    lengths = d.lengths
    cost = quantize(np.log(lengths))
    base = data["base"]
    logit = data["full"]
    cheap = intercept(base)
    final = intercept(logit)
    paid = np.ones_like(final, dtype=bool)
    zero = np.zeros_like(paid)
    pos = order(cheap)

    def response(name, a, read):
        rank = order(a)
        priced = order(a - cost)
        if isinstance(read, tuple):
            low, high = read
            known = low == high
            read = required(rank, a, high, known, 32) | required(
                priced, a - cost, high - cost, known, 32
            )
        return name, measures(d, rank, priced, lengths, read, sizes)

    if stage == "core":
        yield response("base", cheap, zero)
        yield response("plain", intercept(data["plain"]), zero)
        yield response("full", final, paid)
        for tag in ("late", "no_size"):
            yield response(tag, intercept(data[tag]), paid)
        for cap in CAPS:
            lo, hi = box(base, cap)
            yield response(f"r{cap}", np.clip(final, lo, hi), (lo, hi))
        with np.load(BASE / f"scores-{j}.npz") as f:
            for tag in ("mixed", "bm", "dense", "late"):
                a = order(f[tag])
                yield (
                    "raw_" + tag,
                    measures(d, a, a, lengths, paid if tag in ("late", "mixed") else zero, sizes),
                )
        with np.load(BASE / f"connection-mixed-{j}.npz") as f:
            s = f["topic"]
            pos_ = order(s)
            ids = gather(f["ids"], pos_)
            old = ids[:, :32]
            priced = -np.logaddexp(0.0, -gather(s, pos_[:, :32])) - np.log(lengths[old])
            yield "topic", measures(d, ids, gather(old, order(priced)), lengths, paid, sizes, True)
        return
    assert stage == "fixed"
    for m in FIXED:
        idx = pos[:, :m]
        observed = np.zeros_like(paid)
        np.put_along_axis(observed, idx, True, axis=1)
        yield response(f"revise_{m}", np.where(observed, final, cheap), observed)
        rank = pos.copy()
        rank[:, :m] = gather(idx, order(gather(final, idx)))
        pr = pos.copy()
        pr[:, :m] = gather(idx, order(gather(final, idx) - cost[idx]))
        yield f"prefix_{m}", measures(d, rank, pr, lengths, observed, sizes)


def collect(part, stage):
    out = []
    start = time.perf_counter()
    for j in titles(part):
        x, y = full(j), gold(j)
        d = Evidence(x, y)
        groups = d.subsets("volume")
        groups["denominator"] = np.ones(d.n, bool)
        if j == 37:
            groups = {"denominator": groups["denominator"]}
        for name, metrics in evaluate(j, stage):
            for subset, use in groups.items():
                if not use.any():
                    continue
                row = dict(method=name, book=j, subset=subset, n=use.sum())
                for key, val in metrics.items():
                    raw = val[use]
                    if (
                        subset == "denominator"
                        and j == 37
                        and (key.startswith("p") or key in ("any8", "w1024", "fraction8"))
                        and key != "possible"
                    ):
                        raw = np.zeros_like(raw)
                    row[key] = raw.mean()
                out.append(row)
        print(part, stage, j, round(time.perf_counter() - start, 1), flush=True)
    return pd.DataFrame(out)


def delta(rows, name, refs):
    out = []
    for group, d in rows.groupby("subset"):
        main = d.loc[d.method == name].set_index("book").sort_index()
        for ref in refs:
            if ref == name:
                continue
            b = d.loc[d.method == ref].set_index("book").sort_index()
            assert np.array_equal(main.index, b.index)
            for k in ("p1", "p8", "p32", "p64", "p128", "p512", "w1024"):
                t = main[k] - b[k]
                if not np.isfinite(t).all():
                    continue
                est, lo, hi = bootstrap(t.to_numpy(), main.index.to_numpy(), n=5000)
                out.append(
                    dict(
                        subset=group,
                        method=name,
                        control=ref,
                        metric=k,
                        n=main.n.sum(),
                        books=len(main),
                        value=main[k].mean(),
                        baseline=b[k].mean(),
                        delta=est,
                        lo=lo,
                        hi=hi,
                        wins=(t > 0).sum(),
                        losses=(t < 0).sum(),
                    )
                )
    return out


def selection(df):
    floor = df.loc["full", list(CHECK)] - 0.01
    allowed = df.loc[["base", "full", *[f"r{a}" for a in CAPS]]]
    valid = allowed.loc[allowed[list(CHECK)].ge(floor, axis=1).all(axis=1)]
    choice = valid.tokens.idxmin()
    fixed = df.loc[df.index.str.startswith(("prefix_", "revise_"))]
    valid = fixed.loc[fixed[list(CHECK)].ge(floor, axis=1).all(axis=1)]
    baseline = valid.tokens.idxmin() if len(valid) else "full"
    return dict(
        preferred=choice,
        competitor=baseline,
        cutoffs=floor.to_dict(),
        quality=df.loc[choice, list(CHECK)].to_dict(),
        cost=float(df.loc[choice, "tokens"]),
    )


def run(part):
    fn = f"whole_{part}"
    rows = pd.concat([collect(part, "core"), collect(part, "fixed")], ignore_index=True)
    summary = rows.groupby(["subset", "method"]).mean(numeric_only=True).drop(columns=["book", "n"])
    ss = rows.groupby(["subset", "method"])
    summary["n"] = ss.n.sum()
    summary["books"] = ss.book.count()
    summary = summary.reset_index()
    pri = summary.loc[summary.subset == "primary"].set_index("method")
    if part == "val":
        cfg = selection(pri)
        BEST.write_text(json.dumps(cfg, indent=2) + "\n")
    else:
        cfg = json.loads(BEST.read_text())
    print(cfg, flush=True)
    compare = list(
        dict.fromkeys(
            [
                cfg["preferred"],
                cfg["competitor"],
                "base",
                "full",
                "no_size",
                "plain",
                "late",
                "raw_bm",
                "raw_dense",
                "raw_late",
                "raw_mixed",
                "topic",
            ]
        )
    )
    details = []
    for name in dict.fromkeys([cfg["preferred"], "full", "base"]):
        details.extend(delta(rows, name, compare))
    rows.to_csv(BASE / f"whole_{part}_by_book.csv", index=False)
    rows.to_csv(OUT.parent / "results" / (fn + "_by_book.csv"), index=False)
    write(fn, summary.to_dict("records"))
    write(fn + "_diff", details)
    print(pri.loc[compare, ["p8", "p32", "w1024", "tokens", "reads"]].round(5), flush=True)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("val", "test")
        run(job)
