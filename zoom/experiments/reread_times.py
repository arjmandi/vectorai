"""Independent accounting and paired whole-title uncertainty for the book service."""

import sys

import numpy as np
import pandas as pd

from src.data import RESULTS

from .common import write


def interval(a, b, groups, mode):
    if not a.index.equals(b.index) or not a.isna().equals(b.isna()):
        raise ValueError("Unmatched data")
    mask = a.notna().to_numpy()
    a, b = a.to_numpy()[mask], b.to_numpy()[mask]
    if not len(a):
        return np.nan, np.nan, np.nan
    ids, inv = np.unique(np.asarray(groups)[mask], return_inverse=True)
    total = np.bincount(inv)
    x, y = np.bincount(inv, weights=a), np.bincount(inv, weights=b)
    take = np.random.default_rng(744265).integers(len(ids), size=(10000, len(ids)))
    if mode == "factor":
        value = y.sum() / x.sum()
        vals = y[take].sum(1) / x[take].sum(1)
    elif mode == "difference":
        value = (x - y).sum() / len(a)
        vals = (x - y)[take].sum(1) / total[take].sum(1)
    else:
        raise ValueError(mode)
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return value, lo, hi


def analyse(task, part):
    tag = f"{task}_reread_live_{part}"
    all_books = pd.read_csv(RESULTS / (tag + "_books.csv"))
    blocks = pd.read_csv(RESULTS / (tag + "_blocks.csv"))
    price = (
        pd.read_csv(RESULTS / (task + "_reread_front_" + part + ".csv"))
        .set_index("book")
        .sort_index()
    )
    if part == "test" and (len(price) != 20 or price.n.sum() != 1953):
        raise ValueError("Incomplete panel")
    if (
        all_books.duplicated(["book", "method"]).any()
        or blocks.duplicated(["book", "method", "start"]).any()
    ):
        raise ValueError("Duplicate service")
    methods = sorted(all_books.method.unique())
    plan = pd.read_csv(RESULTS / (tag + "_plan.csv"))
    if set(methods) != set(plan.method):
        raise ValueError("A policy is absent")
    pilot = part == "pilot"
    baseline = (
        None if pilot else pd.read_csv(RESULTS / (task + "_reread_test.csv")).set_index("method")
    )
    key = "review_full_32_local"
    panel = {k: all_books[all_books.method == k].set_index("book").sort_index() for k in methods}
    original = panel[key]
    summary, delta = [], []
    for name in methods:
        books = panel[name]
        if not books.index.equals(price.index) or not np.array_equal(books.n, price.n):
            raise ValueError("Mismatched title or request")
        batch = blocks[blocks.method == name]
        rows = batch.groupby("book")[["seconds", "reads", "tokens", "n"]].sum()
        if not np.allclose(rows, books[rows.columns]):
            raise ValueError("Blocks do not add up")
        if ((batch.quota >= 0) & (batch.tokens > batch.quota)).any() or not np.allclose(
            books.front, price.total
        ):
            raise ValueError("Invalid budget or wrong front end")
        if not np.allclose(books.review, books.load + books.seconds) or not np.allclose(
            books.total, books.front + books.review
        ):
            raise ValueError("Arithmetic error in wall-time accounting")
        n = books.n.sum()
        if not pilot and books.eligible.sum() != (1861 if task == "volume" else 1953):
            raise ValueError("Language denominator changed")
        summary.append(
            dict(
                method=name,
                n=n,
                books=len(books),
                eligible=books.eligible.sum(),
                four_n=books.four_n.sum(),
                front=books.front.sum(),
                transfer=books.load.sum(),
                plan=books.plan.sum(),
                verify=books.verify.sum(),
                finish=books.finish.sum(),
                review=books.review.sum(),
                total=books.total.sum(),
                reads=books.reads.sum() / n,
                skips=books.skips.sum() / n,
                tokens=books.tokens.sum() / n,
                padded=books.padded.sum() / n,
                share=books.tokens.sum() / original.tokens.sum(),
                p95_block=np.quantile(batch.seconds, 0.95),
                complete=books.complete.mean(),
                coverage=books.coverage.mean(),
                four=books.four.mean(),
                hit1=books.hit1.mean(),
                replay=np.nan if pilot else baseline.loc[name, "complete"],
                replay_coverage=np.nan if pilot else baseline.loc[name, "coverage"],
            )
        )
        for ref, y in panel.items():
            if ref == name:
                continue
            groups = np.where(books.index == 37, 35, books.index)
            for field in ("complete", "coverage", "hit1", "four", "total", "review"):
                mode = "factor" if field in ["total", "review"] else "difference"
                score, lo, hi = interval(books[field], y[field], groups, mode)
                delta.append(
                    dict(method=name, ref=ref, metric=field, unit=mode, value=score, lo=lo, hi=hi)
                )
    write(tag, summary)
    write(tag + "_diff", delta)
    print(
        pd.DataFrame(summary)[["method", "n", "total", "review", "complete", "coverage"]].to_string(
            index=False
        ),
        flush=True,
    )


if __name__ == "__main__":
    analyse(*sys.argv[1:])
