"""Whole-book extraction and permissive splice upper bounds."""

import csv
import sys
from time import perf_counter as clock

import numpy as np

from src.cilantro import METHODS, PIECES, WIDTHS, Index, summarize
from src.data import RESULTS, key
from src.dill import Source
from src.guten import Shelf, check
from src.velocity_store import check_seals

from .common import tokens, write


def load(name):
    with (RESULTS / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def build():
    from .camellia_check import answer_data
    from .guten_data import catalog, inputs

    books = catalog("test")
    refs = answer_data(books)
    out = []
    older = {int(r["book"]): r for r in load("marigold_supply") if r["split"] == "test"}
    check(len(books) == len(older) == 60)
    for j, m in enumerate(books):
        now = clock()
        ix = int(m["book"])
        b = inputs(m)
        ans = sorted(refs[ix])
        index = Index.make(Source.make(Shelf.build(b.chunks), tokens))
        row = {"book": ix, "n": len(ans), "words": len(index.part)}
        check(row["words"] == int(m["words"]) and row["n"] == 30)
        for q, (qid, ref) in zip(b.questions, ans, strict=True):
            check(key(q) == qid)
            v = summarize(index, tokens(q), tokens(ref))
            for group, data in v.items():
                for label, result in data.items():
                    tag = f"{group}_{label}"
                    row[tag] = row.get(tag, 0) + result
        r = older[ix]
        check(
            row["info_tokens"] == int(float(r["words"]))
            and row["info_nonquestion"] == int(float(r["novel"]))
        )
        for k in ("f1", "novel"):
            check(row["guard_chunk_48_" + k] >= float(r["best_" + k + "_224"]) - 1e-8)
        out.append(row)
        print(
            j + 1, ix, row["words"], row["guard_chunk_48_em"], round(clock() - now, 3), flush=True
        )
    return out


def report(rows):
    n = len(rows)
    check(
        n == 60
        and len(set(int(r["book"]) for r in rows)) == 60
        and all(int(r["n"]) == 30 for r in rows)
    )
    seed = 82481
    draws = 10000
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, n, (draws, n))
    weights = np.array([np.bincount(u, minlength=n) for u in ids]) / 1800.0
    summary = []
    paired = []

    def num(x):
        return np.array([float(r[x]) for r in rows])

    def stats(x):
        lo, hi = np.quantile(weights @ x, [0.025, 0.975])
        return dict(
            mean=float(x.sum() / 1800.0), lo=float(lo), hi=float(hi), draws=draws, seed=seed
        )

    for name in rows[0]:
        if name in ("book", "n", "words"):
            continue
        x = num(name)
        summary.append(dict(name=name, total=float(x.sum()), **stats(x)))

    def diff(a, b, label):
        x = num(a + "_" + label) - num(b + "_" + label)
        check(x.min() >= -1.0e-8)
        paired.append(dict(a=a, b=b, label=label, **stats(x * 100)))

    for mode in METHODS:
        for w in WIDTHS:
            if mode == "guard_chunk" and w == 48:
                continue
            for k in ("f1", "novel", "em", "bag"):
                diff(f"{mode}_{w}", "guard_chunk_48", k)
    for w in WIDTHS:
        for cap in PIECES[1:]:
            a = f"splice_{cap if cap > 0 else 'any'}_{w}"
            diff(a, "splice_1_48", "exact")
            diff(a, "splice_1_48", "copied")
    return summary, paired


def run(action):
    check(action in ("export", "verify", "replay"))
    check_seals("CILANTRO-PLAN", "CILANTRO-CODE", "GUTEN-DATA", "MARIGOLD-RESULTS")
    if action != "export":
        check_seals("CILANTRO-COUNTS")
    rows = build() if action != "replay" else load("cilantro_books")
    data = report(rows)
    for suffix, v in zip(("books", "summary", "paired"), (rows, *data), strict=True):
        name = "cilantro_" + suffix
        if action == "export":
            write(name, v)
        else:
            for a, b in zip(v, load(name), strict=True):
                check(set(a) == set(b))
                for k, x in a.items():
                    if str(x) != b[k]:
                        check(abs(float(x) - float(b[k])) < 1e-10)
    print("verified", action, len(rows), len(data[0]), len(data[1]))


if __name__ == "__main__":
    run(sys.argv[1])
