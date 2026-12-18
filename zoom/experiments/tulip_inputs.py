"""Tokenize the fixed set of paid regions into exact growing prefixes, without book labels."""

import sys
from time import perf_counter as clock

import numpy as np

from src.azalea import shortlist
from src.azalea_scope import Guard
from src.guten import Shelf
from src.petal import check
from src.tulip import COUNTS, Prompt, grid, package, path, save, source, weights
from src.velocity_store import check_seals

from .common import write
from .guten_capture import load
from .guten_data import catalog, inputs
from .rooted_data import tab


def build(m, t, fine):
    stamp, d = load(m)
    book = inputs(m)
    shelf = Shelf.build(book.chunks)
    bounds = Guard.from_shelf(shelf).bounds
    keep = shortlist(d)
    check(keep.shape == (30, 8))
    endpoints = []
    edges = [0]
    rows = []
    for i, question in enumerate(book.questions[: 2 if fine else 30]):
        for j, k in enumerate(keep[i]):
            lo, hi, p = [int(d[name][i, k]) for name in ("lo", "hi", "parent")]
            check(0 <= lo < hi <= shelf.n)
            exact = grid(lo, hi, bounds, 1 if fine else 8)
            coarse = set(grid(lo, hi, bounds, 8))
            sparse = set(grid(lo, hi, bounds, 16))
            check(sparse <= coarse <= set(exact))
            for u in exact:
                excerpt = shelf.cut(p, lo, u) if u > lo else ""
                check(len(excerpt.split()) == u - lo)
                rows.append(t(question, excerpt))
                level = 0 if u == lo or u == hi else 1 if u in sparse else 2 if u in coarse else 3
                endpoints.append((i, j, k, lo, hi, u, level))
            edges.append(len(rows))
    return stamp["book"]["sha"], package(
        rows, items=np.asarray(endpoints, "i"), edges=np.asarray(edges, "i")
    )


def run(stage):
    check(stage in (*COUNTS, "pilot"))
    check_seals(
        "TULIP-PLAN",
        "PETAL-PLAN",
        "TULIP-INPUT-CODE",
        "GUTEN-DATA",
        "AZALEA-CORE",
        "AZALEA-SCOPE-CODE",
        "GUTEN-CAPTURE",
    )
    fine = stage == "pilot"
    weights(fine)
    tok = Prompt()
    dest = "fine" if fine else "raw"
    rows = []
    for m in catalog("train" if fine else stage):
        t = clock()
        base, d = build(m, tok, fine)
        f = path(m["book"], dest)
        sha = save(f, d)
        checked, sequences = source(m["book"], sha, dest)
        check(np.array_equal(d["items"], checked["items"]))
        level = d["items"][:, -1]
        rows.append(
            dict(
                split=stage,
                book=m["book"],
                input=m["input"],
                base=base,
                questions=d["items"][-1, 0] + 1,
                cores=len(d["edges"]) - 1,
                prompts=len(level),
                endpoints=int((level == 0).sum()),
                step16=int((level <= 1).sum()),
                step8=int((level <= 2).sum()),
                tokens=len(d["ids"]),
                maximum=int(np.diff(d["ptr"]).max()),
                bytes=f.stat().st_size,
                elapsed=clock() - t,
                sha=sha,
            )
        )
        print(
            stage,
            len(rows),
            m["book"],
            len(sequences),
            len(d["ids"]),
            round(rows[-1]["elapsed"], 3),
            flush=True,
        )
        if fine:
            break
    check(len(rows) == (1 if fine else COUNTS[stage]))
    write("tulip_inputs_" + stage, rows)
    check(len(tab("tulip_inputs_" + stage)) == len(rows))
    print("verified", stage, sum(r["prompts"] for r in rows), sum(r["tokens"] for r in rows))


if __name__ == "__main__":
    run(sys.argv[1])
