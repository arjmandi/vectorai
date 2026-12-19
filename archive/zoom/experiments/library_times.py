"""Compute joint service price, exact-search tests and title-level outcome contrasts."""

import argparse
from itertools import product

import numpy as np
import pandas as pd

from src.data import RESULTS

from .common import write
from .library_live import BASES, SUITE, stage
from .library_report import Evaluation
from .library_route import HOME

FIELDS = ("complete8", "coverage8", "complete32", "coverage32")
TARGETS = ("count", "cheap", "loose", "top2", "terms", "step", "sum")
COST = (
    "total",
    "gate",
    "queries",
    "search",
    "local",
    "output",
    "opened",
    "touched",
    "calls",
    "bytes",
)


def setup(data, m, tag):
    kind = SUITE[tag][0]
    charge = 0.0
    size = 0
    prep = data.read
    sse = kind in ("rrf4", "primary", "cheap")
    dense = kind in ("bge", "rrf2", "rrf4", "primary")
    if kind not in BASES:
        charge += (
            data.titles_write + data.titles_read + data.reader + m.lex + m.save + data.books_load
        )
        size += m.term_bytes + data.gate_bytes
    if kind in ("bm", "rrf2", "rrf4"):
        charge += data.bm
        size += data.lex_bytes
    if sse:
        charge += m.sse + data.sse
        size += m.sse_bytes
    if dense:
        charge += m.bge_write + data.bge
        size += m.bge_bytes
    if (sse or dense) and kind in BASES:
        charge += data.assemble
    return float(prep + charge), int(size + data.source)


def times(frame, curve, extra, name):
    pivot = frame.pivot(index="offset", columns="method", values="total")
    rates = frame.groupby("offset").n.first().to_numpy()
    exact = curve.loc["full", list(FIELDS)]
    curve["deficit"] = (exact - curve[list(FIELDS)]).max(axis=1)
    curve["allowed"] = curve.deficit <= 0.01 + 1.0e-12
    curve["strict"] = curve.deficit <= 1.0e-12
    rng = np.random.default_rng(591423)
    blocks = rng.integers(len(pivot), size=(5000, len(pivot)))
    freq = np.array([np.bincount(v, minlength=len(pivot)) for v in blocks])
    n_req = sum(rates)
    warm = freq @ pivot.values * n_req / (freq @ rates)[:, None]
    can = curve[curve.allowed].sort_values("total")
    print(
        can[
            [
                "total",
                "prep",
                "all",
                "complete8",
                "coverage8",
                "complete32",
                "coverage32",
                "deficit",
            ]
        ]
        .round(5)
        .to_string()
    )
    pairs = []
    for run, base in product(pivot.columns, pivot.columns):
        if run == base:
            continue
        a = pivot.columns.get_loc(run)
        b = pivot.columns.get_loc(base)
        r = curve.loc[run]
        s = curve.loc[base]
        u, v = extra[run], extra[base]
        speed = warm[:, b] / warm[:, a]
        cold = (warm[:, b] + v) / (warm[:, a] + u)
        difference = warm[:, b] - warm[:, a]
        value = s.total / r.total
        delta = (s.total - r.total) / n_req
        first = (
            0 if u <= v and delta > 0 else int(np.floor((u - v) / delta) + 1) if delta > 0 else -1
        )
        lo, hi = np.quantile(speed, [0.025, 0.975])
        coldlo, coldhi = np.quantile(cold, [0.025, 0.975])
        mind, maxd = np.quantile(difference, [0.025, 0.975])
        pairs.append(
            dict(
                method=run,
                base=base,
                n=n_req,
                blocks=len(pivot),
                ratio=value,
                low=lo,
                high=hi,
                with_index=s["all"] / r["all"],
                cold_low=coldlo,
                cold_high=coldhi,
                delta=s.total - r.total,
                delta_low=mind,
                delta_high=maxd,
                crossover=first,
                reference_ok=s.allowed,
                self_ok=r.allowed,
            )
        )
    write(name + "_ratio", pairs)
    curve.sort_values("total").to_csv(RESULTS / (name + ".csv"))


def bill(name):
    part = stage(name)
    tag = f"library_live_{name}"
    f = pd.read_csv(RESULTS / (tag + "_blocks.csv"))
    assert set(f.method) == set(SUITE)
    assert (f.groupby("offset").method.nunique() == len(SUITE)).all()
    assert not f.duplicated(["offset", "method"]).any()
    assert (f.groupby("offset").n.nunique() == 1).all()
    info = pd.read_csv(RESULTS / (tag + "_setup.csv")).iloc[0]
    m = pd.read_csv(RESULTS / f"library_fit_books_{part}.csv").sum(numeric_only=True)
    truth = Evaluation(part)
    n = len(truth.book.need) if name == "test" else 128 if name == "pilot" else 9
    assert (f.groupby("method").n.sum() == n).all()
    keep = truth.book.groups["primary"][:n]
    table = []
    checks = []
    extra = {}
    data = HOME / f"library_{part}_forecast.npz"
    reference = {}
    if data.exists():
        with np.load(data) as r:
            reference = {k: r["main" + str(k)][:n] for k in (8, 32)}
    with np.load(RESULTS / (tag + "_predictions.npz")) as values:
        for method in SUITE:
            row = f[f.method == method]
            detail = row[list(COST)].sum().to_dict()
            a = {k: values[method + "_" + str(k)] for k in (8, 32)}
            for k, view in a.items():
                target = truth.book.maps["primary"]
                if n < len(target[0]):
                    truth.book.maps["primary"] = (target[0][:n], target[1][:n])
                hit = truth.book.evaluate(view)
                truth.book.maps["primary"] = target
                u = (np.bitwise_count(np.bitwise_or.reduce(hit, 1)) / truth.book.need[:n])[keep]
                detail["complete" + str(k)] = np.mean(u == 1)
                detail["coverage" + str(k)] = u.mean()
                if reference and method in ("count", "full", "step", "sum"):
                    checks.append(
                        dict(
                            model=method,
                            k=k,
                            n=n,
                            indices=np.sum(reference[k] != view),
                            sets=np.sum(
                                np.any(np.sort(reference[k], 1) != np.sort(view, 1), axis=1)
                            ),
                        )
                    )
            if name == "test":
                truth.evaluate(method, a)
            prep, size = setup(info, m, method)
            extra[method] = prep
            detail.update(
                method=method,
                prep=prep,
                indexed=size,
                n=n,
                eligible=keep.sum(),
                ms=1000 * detail["total"] / n,
                p95=1000 * np.quantile(row.total / row.n, 0.95),
                scans=detail["opened"] / n,
                fraction=detail["touched"] / (m.n * n),
                gap=row.gap.max(),
            )
            detail["all"] = prep + detail["total"]
            table.append(detail)
    if checks:
        write(tag + "_parity", checks)
    if name == "test":
        # Identical requests and bootstrap draws across controls.
        truth.finish(tag, "count", extra=("cheap", "top1", "top2"))
    times(f, pd.DataFrame(table).set_index("method"), extra, tag)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=("test", "smoke", "pilot"))
    bill(p.parse_args().name)
