"""Aggregate independent context grades. All contrasts can be recomputed from per-book counts."""

import csv
import sys
from itertools import product

import numpy as np

from src.data import RESULTS
from src.velocity_store import check_seals
from src.voice_encoder import digest
from src.wisteria import METHODS, WIDTHS

from .common import write
from .guten_data import catalog, require
from .reader_replay import compare, records

PAIRS = (
    ("fusion", "without"),
    ("field", "bm25"),
    ("fusion", "bm25"),
    ("all", "fusion"),
    ("all", "modern"),
    ("all", "cheap"),
    ("all", "without"),
    ("all", "bm25"),
    ("without", "bm25"),
)
SCORES = ("hit", "piece", "strict")
TOTALS = (
    "tokens",
    "pieces",
    "missing",
    "empty",
    "under",
    "cut",
    "unstable",
    "flat_only",
    "piece_only",
    "normalized_only",
    "exact_only",
    *SCORES,
    "hit_lost",
    "piece_lost",
    "strict_lost",
)
NAMES = ("wisteria_scores", "wisteria_paired")
SEED = 81617
DRAWS = 10000


def aggregate():
    from .wisteria_read import local

    books = []
    logs = records("wisteria_record")
    require(len(logs) == 100)
    for info, meta in zip(logs, catalog(), strict=True):
        idx = int(info["book"])
        require(meta["book"] == str(idx) and meta["split"] == info["split"])
        require(digest(local(idx)) == info["data"])
        with local(idx).open() as f:
            obs = list(csv.DictReader(f))
        require(len(obs) == int(info["contexts"]) == 30 * len(METHODS) * len(WIDTHS))
        keys = list(product(range(30), METHODS, WIDTHS))
        require(
            all(
                (int(r["q"]), r["method"], int(r["width"])) == k
                and r["book"] == info["book"]
                and r["split"] == meta["split"]
                for r, k in zip(obs, keys, strict=True)
            )
        )
        sample = {
            k: np.array([int(r[k]) for r in obs]).reshape(30, len(METHODS), len(WIDTHS))
            for k in TOTALS
        }
        for name in SCORES:
            answer = sample[name]
            require(np.isin(answer, [0, 1]).all())
            require(
                (np.maximum(-np.diff(answer, axis=-1), 0) == sample[name + "_lost"][:, :, 1:]).all()
            )
        require(np.array_equal(sample["under"], (sample["tokens"] < np.array(WIDTHS))))
        for j, m in enumerate(METHODS):
            for k, width in enumerate(WIDTHS):
                row = dict(book=idx, split=meta["split"], method=m, width=width, n=30)
                for name, X in sample.items():
                    row[name] = int(X[:, j, k].sum())
                for a, b in PAIRS:
                    if a != m:
                        continue
                    for name in SCORES:
                        z = sample[name][:, j, k] - sample[name][:, METHODS.index(b), k]
                        row[f"wins_{name}_{b}"] = int(np.sum(z > 0))
                books.append(row)
    keys = sorted(
        set().union(*(row.keys() for row in books))
        - set(["book", "split", "method", "width", "n", *TOTALS])
    )
    for r in books:
        for k in keys:
            r.setdefault(k, -1)
    return books


def arrays(rows):
    require(len(rows) == 100 * len(METHODS) * len(WIDTHS))
    pairs = [(int(m["book"]), m["split"]) for m in catalog()]
    shape = (len(pairs), len(METHODS), len(WIDTHS))
    require(
        [(int(r["book"]), r["split"], r["method"], int(r["width"])) for r in rows]
        == [(i, s, m, w) for (i, s), m, w in product(pairs, METHODS, WIDTHS)]
    )
    vals = {
        k: np.asarray([int(r[k]) for r in rows], dtype="i8").reshape(shape)
        for k in rows[0]
        if k not in ("book", "split", "method", "width")
    }
    take = vals["n"]
    require(
        (take == 30).all()
        and (vals["tokens"] > 0).all()
        and (vals["tokens"] <= np.array(WIDTHS) * take).all()
    )
    require((vals["pieces"] > 0).all() and (vals["pieces"] <= 20 * take).all())
    for name in TOTALS[2:]:
        require(((0 <= vals[name]) & (vals[name] <= take)).all())
    require(np.array_equal(vals["hit"] - vals["piece"], vals["flat_only"] - vals["piece_only"]))
    require(
        np.array_equal(vals["hit"] - vals["strict"], vals["normalized_only"] - vals["exact_only"])
    )
    for s in SCORES:
        losses = vals[s + "_lost"]
        require(not losses[:, :, 0].any())
        require(
            (
                (vals[s][:, :, :-1] - losses[:, :, 1:] <= vals[s][:, :, 1:])
                & (losses[:, :, 1:] <= vals[s][:, :, :-1])
                & (losses[:, :, 1:] + vals[s][:, :, 1:] <= take[:, :, 1:])
            ).all()
        )
    return vals


def compute(rows):
    v = arrays(rows)
    draws = (
        np.random.default_rng(SEED).multinomial(100, np.full(100, 0.01), size=DRAWS).astype("f8")
    )
    totals = []
    comparisons = []
    for k, w in enumerate(WIDTHS + (0,)):
        # Width 0 reports the equally weighted average over six log-spaced widths.
        def take(x, k=k, w=w):
            return x[:, :, k] if w else x.sum(2)

        n = take(v["n"]).sum(0)
        require(n.min() == n.max() and n[0] == 3000 * (1 if w else len(WIDTHS)))
        for j, name in enumerate(METHODS):
            counts = {key: int(take(v[key])[:, j].sum()) for key in TOTALS}
            totals.append(
                dict(
                    method=name,
                    width=w,
                    n=int(n[j]),
                    **counts,
                    per_case=counts["tokens"] / n[j],
                    **{s + "_pct": 100 * counts[s] / n[j] for s in SCORES},
                )
            )
        for aa, bb in PAIRS:
            a, b = METHODS.index(aa), METHODS.index(bb)
            for s in SCORES:
                outcome = take(v[s])
                d = outcome[:, a] - outcome[:, b]
                win = take(v[f"wins_{s}_{bb}"])[:, a]
                loss = win - d
                require(
                    np.all(
                        (win >= 0)
                        & (win <= outcome[:, a])
                        & (loss >= 0)
                        & (loss <= outcome[:, b])
                        & (outcome[:, a] + loss <= take(v["n"])[:, a])
                    )
                )
                sample = (draws @ d.astype("f8")) * (100 / n[a])
                lo, hi = np.quantile(sample, [0.025, 0.975])
                comparisons.append(
                    dict(
                        first=aa,
                        other=bb,
                        score=s,
                        width=w,
                        n=n[a],
                        wins=int(win.sum()),
                        losses=int(loss.sum()),
                        books_up=int(np.sum(d > 0)),
                        books_down=int(np.sum(d < 0)),
                        gain=100 * d.sum() / n[a],
                        lo=lo,
                        hi=hi,
                    )
                )
    return totals, comparisons


def main(step):
    check_seals("WISTERIA-PLAN", "WISTERIA-CORE", "WISTERIA-REPORT", "WISTERIA-READ", "GUTEN-DATA")
    if step == "export":
        require(not any((RESULTS / (n + ".csv")).exists() for n in NAMES + ("wisteria_books",)))
        rows = aggregate()
        results = compute(rows)
        write("wisteria_books", rows)
        for k, tab in zip(NAMES, results, strict=True):
            write(k, tab)
        print(len(rows), *(len(x) for x in results))
    elif step == "verify":
        check_seals("WISTERIA-RESULTS")
        logs = records("wisteria_record")
        for r, m in zip(logs, catalog(), strict=True):
            require(r["book"] == m["book"] and r["split"] == m["split"])
            require(
                int(r["contexts"]) == 1440
                and 48 <= int(r["independent"]) <= 1440
                and all(len(r[x]) == 64 for x in ("sha256", "data"))
            )
        for k, tab in zip(NAMES, compute(records("wisteria_books")), strict=True):
            print(k, compare(records(k), tab))
    else:
        raise ValueError(step)


if __name__ == "__main__":
    main(sys.argv[1])
