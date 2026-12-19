"""Read predictions once sealed, compute all-source recovery and matched differences."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.admission_proof import quotas
from src.data import RESULTS

from .common import write
from .motif_read import LIMITS, saved
from .motif_select import WIDTHS
from .pivot_eval import COLUMNS, counts, get_book, records, statistics
from .volume_data import titles


def locked(part):
    file = saved(part)
    digest, key = Path(f"MOTIFS_DECISIONS_{part}.sha256").read_text().split()
    if (
        Path(key).resolve() != file.resolve()
        or digest != hashlib.sha256(file.read_bytes()).hexdigest()
    ):
        raise ValueError("Seal every response before using the outcome keys")
    with np.load(file) as s:
        fields = dict(s)
    labels = fields["methods"].tolist()
    if len(set(labels)) != len(labels) or not np.array_equal(
        np.unique(fields["book"]), titles(part)
    ):
        raise ValueError("Check coverage")
    return fields, labels


def tabulate(part):
    d, labels = locked(part)
    for j in titles(part):
        b = d["book"] == j
        np.testing.assert_array_equal(d["request"][b], np.arange(b.sum()))
        ids = d["ids"][b]
        meta = get_book(j, ids)
        meta["groups"].pop("four_visible", None)
        args = meta["hit"], meta["cost"], meta["needed"]
        for k, name in enumerate(labels):
            rank = d["rank"][b, k]
            if not np.all(np.sort(rank, axis=1) == np.arange(512)):
                raise ArithmeticError("Every address must occur exactly once")
            yield from records(meta, name, counts(rank, *args, WIDTHS), "count", WIDTHS)
            mask = np.unpackbits(d["shown"][b, k], axis=2).astype(bool)
            paid = quotas(meta["cost"], LIMITS, mask)
            bits = np.bitwise_or.reduce(meta["hit"][:, None, :] * mask, axis=2)
            v = statistics(bits, paid, meta["needed"][:, None], mask.sum(2), np.zeros_like(paid))
            yield from records(meta, name, v, "words", LIMITS)


def include_pivot(table, part):
    old = pd.read_csv(RESULTS / f"pivot_{part}_books.csv")
    old = old[(old["mode"] == "count") & (old.subset != "four_visible") & old.cap.isin(WIDTHS)]
    a = old[old.method == "direct"]
    b = table[
        (table.method == "prior") & (table["mode"] == "count") & table.cap.isin(a.cap.unique())
    ]
    key = ["book", "subset", "cap"]
    for v in ("n", "complete", "fraction", "any"):
        np.testing.assert_allclose(
            a.sort_values(key)[v].to_numpy(), b.sort_values(key)[v].to_numpy(), atol=2e-14
        )
    pivot = old[old.method == "policy"].copy()
    pivot["method"] = "pivot"
    return pd.concat([table, pivot], ignore_index=True)


def summary(table):
    for (mode, sub, cap, method), g in table.groupby(["mode", "subset", "cap", "method"]):
        if g.book.duplicated().any():
            raise ValueError("Duplicate record")
        n = g.n.sum()
        correct = np.dot(g.n, g.complete)
        if abs(correct - round(correct)) > 1.0e-7:
            raise ValueError("Nonintegral completed count")
        yield dict(
            mode=mode,
            subset=sub,
            cap=cap,
            method=method,
            books=len(g),
            n=n,
            success=round(correct),
            **g[COLUMNS].mean().to_dict(),
            **{"pooled_" + key: np.average(g[key], weights=g.n) for key in COLUMNS},
        )


def differences(table):
    rng = np.random.default_rng(95470)
    for (mode, sub, cap), g in table[table.subset.isin(["primary", "hop4"])].groupby(
        ["mode", "subset", "cap"]
    ):
        n = g.book.nunique()
        draws = rng.integers(n, size=(8192, n))
        for metric in ("complete", "fraction"):
            x = g.pivot(index="book", values=metric, columns="method")
            if x.isna().any().any():
                raise ValueError("Missing comparisons")
            tests = [("selected", k) for k in x.columns if k != "selected"]
            tests.extend(
                [
                    ("flow_" + suffix, k + "_" + suffix)
                    for k in ("first", "words", "steps")
                    for suffix in ("each", "large", "finish")
                ]
            )
            tests.extend(
                [(m + "_finish", m + "_large") for m in ("first", "flow", "steps", "words")]
            )
            tests.extend([("general", "prior"), ("by_flow", "by_steps")])
            delta = np.column_stack([(x[a] - x[b]).to_numpy() for a, b in tests])
            samples = delta[draws].mean(1)
            low, ordinary_l, ordinary_h, high = np.quantile(
                samples, [0.0125, 0.025, 0.975, 0.9875], axis=0
            )
            for i, (a, b) in enumerate(tests):
                yield dict(
                    mode=mode,
                    subset=sub,
                    cap=cap,
                    metric=metric,
                    method=a,
                    control=b,
                    titles=n,
                    delta=delta[:, i].mean(),
                    lo=ordinary_l[i],
                    hi=ordinary_h[i],
                    lo2=low[i],
                    hi2=high[i],
                    up=(delta[:, i] > 1.0e-12).sum(),
                    down=(delta[:, i] < -1.0e-12).sum(),
                )


def report(part):
    table = include_pivot(pd.DataFrame(list(tabulate(part))), part)
    table.to_csv(RESULTS / f"motif_books_{part}.csv", index=False)
    score = list(summary(table))
    write(f"motif_results_{part}", score)
    write(f"motif_effect_{part}", list(differences(table)))
    x = pd.DataFrame(score)
    print(
        x[
            (x["mode"] == "count")
            & (x.cap == 32)
            & (x.subset == "hop4")
            & x.method.isin(("selected", "pivot", "prior"))
        ][["method", "n", "success", "complete", "fraction"]]
    )


if __name__ == "__main__":
    for job in sys.argv[1:]:
        report(job)
