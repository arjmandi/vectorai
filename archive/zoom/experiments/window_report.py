"""Read the complete timing and all-length evidence. Count a book's writing cost once."""

import sys

import numpy as np
import pandas as pd

from src.data import RESULTS

from .common import write
from .window_lookup import METHODS, SIZES
from .window_schedule import METHODS as TRACKS


def read(key, stage):
    return pd.read_csv(RESULTS / f"window_{key}_{stage}.csv", keep_default_na=False)


def groups(df, stage):
    if stage == "scale":
        for j, g in df.groupby("book"):
            yield str(j), g
    elif stage == "books":
        yield "main", df[df.group != "preset"]
        for k, g in df.groupby("group"):
            yield k, g


def cost(stage):
    bills = read("books", stage).set_index("book")
    observed = read("lookup", stage)
    # 72 previous questions, 16 short presets, four per complete test label.
    n = 168 if stage == "books" else 4
    if len(observed) != n * len(METHODS) * len(SIZES) * 4:
        raise ValueError("Check batch count")
    ids = ["book", "index", "group", "mix", "n", "method"]
    base = observed.groupby(ids, sort=False, as_index=False)[
        ["setup_ns", "event_ns", "lookup_ns", "retained", "working", "score", "length"]
    ].mean()
    if len(base) * 2 != len(observed):
        raise ArithmeticError("Mismatched repeats")
    records = []
    compare = []
    for group, d in groups(base, stage):
        for (mix, n), g in d.groupby(["mix", "n"]):
            s = g.copy()
            if s.groupby(["book", "index"]).score.nunique().max() != 1:
                raise ArithmeticError("Disagreement on match scores")
            per = s.groupby("book")["index"].transform("nunique").to_numpy()
            b = bills.loc[s.book]
            old = s.method.isin(("dense", "sparse")).to_numpy()
            share = np.where(
                old, 0, np.where(s.method.to_numpy() == "ondemand", b.code_ns, b.post_ns)
            )
            s["writing"] = share / per
            s["warm"] = s.lookup_ns
            s["request"] = s.lookup_ns + s.setup_ns
            s["total"] = s.request + s.writing
            count = s.book.nunique()
            draws = np.random.default_rng(9736).multinomial(count, [1.0 / count] * count, size=5000)
            meta = dict(group=group, mix=mix, n=n, books=count, requests=len(s) // len(METHODS))
            for method, m in s.groupby("method"):
                records.append(
                    dict(
                        **meta,
                        method=method,
                        commands=n * len(m),
                        words=m.length.sum(),
                        checksum=m.score.sum(),
                        writing_ms=m.writing.sum() / 1e6,
                        setup_ms=m.setup_ns.sum() / 1e6,
                        event_ms=m.event_ns.sum() / 1e6,
                        lookup_ms=m.warm.sum() / 1e6,
                        request_ms=m.request.sum() / 1e6,
                        total_ms=m.total.sum() / 1e6,
                        ns_each=m.warm.mean() / n,
                        amortized=m.total.mean() / n,
                        retained=m.retained.mean(),
                        peak_retained=m.retained.max(),
                        peak_transient=m.working.max(),
                    )
                )
            for clock in ("warm", "request", "total"):
                unit = s.pivot(index=["book", "index"], columns="method", values=clock)
                unit["best_direct"] = unit[["ondemand", "dense", "sparse"]].min(axis=1)
                aggregate = unit.groupby(level="book").sum()
                ref = aggregate.snapshot16.to_numpy()
                for alt in aggregate:
                    if alt == "snapshot16":
                        continue
                    slow = aggregate[alt].to_numpy()
                    ratio = (draws @ slow) / (draws @ ref)
                    lo, hi = np.quantile(ratio, [0.025, 0.975])
                    compare.append(
                        dict(
                            **meta,
                            clock=clock,
                            method="snapshot16",
                            control=alt,
                            ratio=slow.sum() / ref.sum(),
                            lo=lo,
                            hi=hi,
                            wins=(unit.snapshot16 < unit[alt]).sum(),
                        )
                    )
    write("window_cost_" + stage, records)
    write("window_diff_" + stage, compare)
    print("checked", stage, len(observed), observed.peak.max(), flush=True)


def progressive(stage):
    raw = read("progress", stage)
    corpus = read("source", stage).set_index("book")
    expected = 4082 if stage == "books" else 4
    if len(raw) != expected or len(raw.drop_duplicates(["book", "index", "mode"])) != expected:
        raise ArithmeticError("Check number of progressions")
    if np.any(raw.regret > raw.available) or np.any((raw.regret > 0) != (raw.obstruction > 0)):
        raise ArithmeticError("Unwitnessed path")
    results = []
    for group, d in groups(raw, stage):
        for mode, s in d.groupby("mode"):
            row = dict(
                group=group,
                mode=mode,
                n=len(s),
                books=s.book.nunique(),
                source_tokens=corpus.loc[s.book.unique()].n.sum(),
                words=s.n.sum(),
                screens=(s.n + 1).sum(),
                tokens=s.tokens.sum(),
                available=s.available.sum(),
                active=s.active.sum(),
                knots=s.knots.sum(),
                exact=(s.regret == 0).sum(),
                worst=s.regret.max(),
                impossible=(s.regret > 0).sum(),
                mean_loss=s.regret.mean(),
                complete_fraction=s.available.sum() / s.tokens.sum(),
                event_bytes=s.event_bytes.sum(),
                peak_events=s.event_bytes.max(),
                peak=s.peak.max(),
                retained=s.retained.sum(),
                evidence=s.proof_bytes.sum(),
                frontier=s.frontier.sum(),
                filtered=s.filtered.sum(),
                plain_tested=s.plain_tested.sum(),
                stages=s.stages.sum(),
                long_zeros=(s.gap_long == 0).sum(),
                short_zeros=(s.gap_short == 0).sum(),
                cuts=s.runs.sum(),
                max_history=s.max_history.max(),
            )
            for k in TRACKS:
                row[k] = s["gap_" + k].mean()
            b = s.groupby("book")[["build_ns", "fast_ns", "plain_ns"]].sum()
            t = corpus.loc[b.index].compile_ns.to_numpy()
            row["write_s"] = t.sum() / 1e9
            row["compile_s"] = b.build_ns.sum() / 1e9
            n = len(b)
            draw = np.random.default_rng(9736).multinomial(n, [1 / n] * n, size=5000)
            for key, extra in (("solver", 0.0), ("total", t + b.build_ns.to_numpy())):
                dense = b.plain_ns.to_numpy() + extra
                light = b.fast_ns.to_numpy() + extra
                ratio = (draw @ dense) / (draw @ light)
                lo, hi = np.quantile(ratio, [0.025, 0.975])
                row.update(
                    {
                        key + "_fast": light.sum() / 1e9,
                        key + "_plain": dense.sum() / 1e9,
                        key + "_speed": dense.sum() / light.sum(),
                        key + "_low": lo,
                        key + "_high": hi,
                    }
                )
            results.append(row)
    write("window_frontier_" + stage, results)
    print("verified", stage, len(raw), raw.peak.max(), flush=True)


if __name__ == "__main__":
    {"lookup": cost, "progress": progressive}[sys.argv[1]](sys.argv[2])
