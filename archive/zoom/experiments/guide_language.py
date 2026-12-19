"""Conditional normalization against 32 disclosed late-interaction guides."""

import json
import sys
import time

import numpy as np
import pandas as pd

from src.data import OUT, RESULTS
from src.price_path import quantize
from src.whole_rank import box, intercept

from .common import write
from .guide_fit import dest
from .hop_data import titles
from .hop_eval import Evidence
from .volume_data import full, gold
from .whole_language import (
    CAPS,
    FIXED,
    delta,
    gather,
    measures,
    order,
    required,
    selection,
)

CHOICE = OUT / "guide_choice.json"
ARMS = ("base", "bare", "guide", "pop", "unit", "seen", "sum")
CANDIDATES = ("guide", "pop", "unit", "sum")


def panel(j):
    with np.load(dest(j)) as f:
        d = dict(f)
    # An affine rescaling of the direct linear score, fixed before validation.
    d["sum"] = d["sum"] / 3.0 - 9.0
    return d


def assess(j, which):
    d = panel(j)
    x, y = full(j), gold(j)
    ev = Evidence(x, y)
    lengths = ev.lengths
    cost = quantize(np.log(lengths))
    charged = np.zeros_like(d["base"], bool)
    np.put_along_axis(charged, d["anchors"], True, axis=1)
    sizes = d["sizes"]
    yes = np.ones_like(charged)
    no = np.zeros_like(charged)

    def one(name, a, required_rows):
        rank = order(a)
        priced = order(a - cost)
        if isinstance(required_rows, tuple):
            low, high = required_rows
            known = (low == high) | charged
            required_rows = charged | (
                required(rank, a, high, known, 32)
                | required(priced, a - cost, high - cost, known, 32)
            )
        return name, measures(ev, rank, priced, lengths, required_rows, sizes)

    if which is None:
        for name in ARMS:
            yield one(name, intercept(d[name]), no if name in ("bare", "base") else yes)
        return
    base = d["base"]
    cheap = intercept(base)
    final = intercept(d[which])
    yield one("full", final, yes)
    for cap in CAPS:
        lo, hi = box(base, cap)
        yield one(f"r{cap}", np.clip(final, lo, hi), (lo, hi))
    pos = order(cheap)
    for k in FIXED:
        idx = pos[:, :k]
        mask = charged.copy()
        np.put_along_axis(mask, idx, True, axis=1)
        yield one(f"revise_{k}", np.where(mask, final, cheap), mask)
        # Compare a reader that only reranks a fixed prefix, retaining the initial tail.
        rank = pos.copy()
        rank[:, :k] = gather(idx, order(gather(final, idx)))
        pr = pos.copy()
        pr[:, :k] = gather(idx, order(gather(final, idx) - cost[idx]))
        yield f"prefix_{k}", measures(ev, rank, pr, lengths, mask, sizes)


def collect(part, which=None):
    rows = []
    t = time.perf_counter()
    for j in titles(part):
        ev = Evidence(full(j), gold(j))
        groups = ev.subsets("volume")
        groups["denominator"] = np.ones(ev.n, bool)
        if j == 37:
            groups = {"denominator": groups["denominator"]}
        for name, metrics in assess(j, which):
            for subset, use in groups.items():
                if not use.any():
                    continue
                row = dict(method=name, book=j, subset=subset, n=use.sum())
                for key, val in metrics.items():
                    v = val[use].mean()
                    if (
                        subset == "denominator"
                        and j == 37
                        and (key.startswith("p") or key in ("any8", "w1024", "fraction8"))
                        and key != "possible"
                    ):
                        v = 0.0
                    row[key] = v
                rows.append(row)
        print(part, which, j, round(time.perf_counter() - t, 1), flush=True)
    return pd.DataFrame(rows)


def run(part):
    fn = f"guide_{part}"
    rows = collect(part)
    if part == "val":
        leaderboard = (
            rows.loc[(rows.subset == "primary") & rows.method.isin(CANDIDATES)]
            .groupby("method")[["p32", "p8", "w1024"]]
            .mean()
        )
        print(leaderboard, flush=True)
        which = leaderboard.sort_values(["p32", "p8", "w1024"], ascending=False).index[0]
    else:
        cfg = json.loads(CHOICE.read_text())
        which = cfg["learner"]
    other = pd.read_csv(RESULTS / f"whole_{part}_by_book.csv")
    other = other[
        other.method.isin(["base", "full", "r0.75", "raw_mixed", "raw_bm", "raw_late", "topic"])
    ].copy()
    other["method"] = "old_" + other.method
    rows = pd.concat([rows, collect(part, which), other], ignore_index=True)
    ss = rows.groupby(["subset", "method"])
    out = ss.mean(numeric_only=True).drop(columns=["book", "n"])
    out["n"] = ss.n.sum()
    out["books"] = ss.book.count()
    summary = out.reset_index()
    pri = summary.loc[summary.subset == "primary"].set_index("method")
    if part == "val":
        cfg = selection(pri)
        cfg["learner"] = which
        CHOICE.write_text(json.dumps(cfg, indent=2) + "\n")
    print(cfg, flush=True)
    focus = list(
        dict.fromkeys(
            [
                cfg["preferred"],
                cfg["competitor"],
                "base",
                "full",
                *ARMS,
                *sorted(other.method.unique()),
            ]
        )
    )
    differences = []
    for name in dict.fromkeys([cfg["preferred"], "full", "base", "seen"]):
        differences.extend(delta(rows, name, focus))
    rows.to_csv(RESULTS / (fn + "_by_book.csv"), index=False)
    write(fn, summary.to_dict("records"))
    write(fn + "_diff", differences)
    print(pri.loc[focus, ["p8", "p32", "w1024", "tokens", "reads"]].round(5), flush=True)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("val", "test")
        run(job)
