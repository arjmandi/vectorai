"""Paired cold and warm effects for the single-question service, from saved times.

Every block is one complete edition. The time statistic is a ratio of sums.
Retrieval scores are macro-averaged on the 19 eligible editions. This program
consumes only the public per-book and per-question tables.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HOME = Path(__file__).resolve().parents[1] / "results"
EXACT = ("all", "minimum", "refund", "fixed", "wide")
ARMS = (*EXACT, "base", "mixed", "bm", "pop", "prefix")


def interval(x, y, kind, seed=7844, reps=10000):
    """Resample the same book indices on both sides. Do not mix units."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or not len(x):
        raise ValueError("Empty or misaligned vectors")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Nonfinite observations")
    idx = np.random.default_rng(seed).integers(0, len(x), (reps, len(x)))
    if kind == "factor":
        if np.any(x <= 0) or np.any(y <= 0):
            raise ValueError("Time must be positive")
        est = y.sum() / x.sum()
        sample = y[idx].sum(1) / x[idx].sum(1)
    elif kind == "difference":
        est = (x - y).mean()
        sample = (x - y)[idx].mean(1)
    else:
        raise ValueError("Unknown statistic")
    lo, hi = np.quantile(sample, [0.025, 0.975])
    return {"books": len(x), "unit": kind, "value": est, "lo": lo, "hi": hi}


def load_tables():
    books = pd.read_csv(HOME / "price_live_test_books.csv")
    events = pd.read_csv(HOME / "price_live_test_queries.csv")
    if set(books.method) != set(ARMS) or set(events.method) != set(ARMS):
        raise ValueError("Incomplete panel")
    if (
        books.duplicated(["book", "method"]).any()
        or events.duplicated(["book", "row", "method"]).any()
    ):
        raise ValueError("Repeated observations")
    counts = events.groupby(["book", "row"]).size()
    if len(counts) != 1953 or not (counts == len(ARMS)).all():
        raise ValueError("Incomplete requests")
    p = {}
    for key in ARMS:
        b = books[books.method == key].set_index("book").sort_index()
        if list(b.index) != list(range(24, 44)) or b.n.sum() != 1953 or b.usable.sum() != 1861:
            raise ValueError("Incomplete service")
        q = events[events.method == key]
        if q.error.any() or (key in EXACT and not q.match_full.all()):
            raise ValueError("Full deployment mismatch")
        if not np.allclose(b.ask + b.write, b.total):
            raise ValueError("Invalid service accounting")
        actual = q.groupby("book")
        for a, truth in (
            (b.n, actual.size()),
            (b.usable, actual.eligible.sum()),
            (b.ask, actual.latency.sum()),
            (b.sweep, actual.sweep.sum()),
            (b.hit, q[q.eligible == 1].groupby("book").complete.mean().reindex(b.index)),
        ):
            if not np.allclose(a, truth, equal_nan=True):
                raise ValueError("Book and event records disagree")
        p[key] = b
    return p, events


def analyse():
    data, events = load_tables()
    intervals, drifts = [], []
    for model, x in data.items():
        for ref, y in data.items():
            if model == ref:
                continue
            for metric in ("total", "ask", "sweep", "hit", "breve", "fraction"):
                a, b = x[metric], y[metric]
                if not a.isna().equals(b.isna()):
                    raise ValueError("Different eligible subsets")
                kind = "factor" if metric in ("total", "ask", "sweep") else "difference"
                score = interval(a.dropna(), b.dropna(), kind)
                intervals.append(dict(method=model, ref=ref, metric=metric, **score))
        q = events[events.method == model]
        v = q[q.eligible == 1]
        effect = interval(x.hit.dropna(), x.original.dropna(), "difference")
        drifts.append(
            dict(
                method=model,
                n=len(q),
                same_order=q.match_original.sum(),
                same_members=(q.shared == 1).sum(),
                fraction_shared=q.shared.mean(),
                eligible=len(v),
                recovered=(v.complete > v.original_hit).sum(),
                lost=(v.complete < v.original_hit).sum(),
                new_hit=x.hit.mean(),
                original_hit=x.original.mean(),
                **effect,
            )
        )
    return pd.DataFrame(intervals), pd.DataFrame(drifts)


if __name__ == "__main__":
    comparisons, drift = analyse()
    comparisons.to_csv(HOME / "price_live_test_diff.csv", index=False)
    drift.to_csv(HOME / "price_live_test_drift.csv", index=False)
    print(drift.to_string(index=False))
