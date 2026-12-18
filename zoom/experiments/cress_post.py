"""Restore only individual responses, without question-only or between-response summaries."""

import sys
from time import perf_counter as clock

import numpy as np

from src.cress_source import OBSERVABLE
from src.cress_store import PAID, address, before, list_books, open_book
from src.guten import check
from src.poppy_features import base_row
from src.poppy_store import graph
from src.tulip import save
from src.velocity_store import check_seals

from .common import tokens, write
from .poppy_inputs import bundle


def verify(cases, src):
    observed = []
    outputs = []
    positions = []
    for case in cases:
        q = tokens(case.question)
        for h, views in enumerate(case.graph.levels):
            for j, view in enumerate(views):
                y, _ = base_row(
                    q, set(q), (), h, case.reply[h][j], case.source[h][j], view, case.sizes[h][j]
                )
                observed.append([y[k] for k in OBSERVABLE])
                outputs.append([y[k] for k in PAID])
                positions.append(case.identity[h][j])
    check(
        np.array_equal(
            np.asarray(observed, "f"), src.x[:, [src.fields.index(k) for k in OBSERVABLE]]
        )
    )
    return np.asarray(outputs, "f"), np.asarray(positions, "i")


def main(split):
    check_seals("CRESS-POST-CODE", "POPPY-FEATURE-CODE", "POPPY-INPUT-CODE")
    rows = []
    for (r, ref), (m, info, cases, _, _, seconds) in zip(
        list_books(split), bundle(split), strict=True
    ):
        t = clock()
        check(r["book"] == m["book"] and info["sha"] == r["source"])
        src = before(r, ref)
        y, positions = verify(cases, src)
        check(np.array_equal(positions, open_book(ref, "source")["nodes"]))
        _, _, names, x = graph(r, True)
        check(np.array_equal(y, x[:, [names.index("local__" + k) for k in PAID]]))
        lengths = np.empty(len(src.input), "i")
        lengths[src.prompt] = y[:, 0]
        check(np.array_equal(lengths[src.prompt], y[:, 0]))
        f = address(r["book"], "paid")
        key = save(f, dict(fields=np.asarray(PAID), paid=y, lengths=lengths))
        rows.append(
            dict(
                split=split,
                book=r["book"],
                source=ref["sha"],
                nodes=len(y),
                features=y.shape[1],
                measurements=len(lengths),
                outputs=lengths.sum(),
                setup=seconds,
                seconds=clock() - t,
                bytes=f.stat().st_size,
                sha=key,
            )
        )
        print(split, len(rows), r["book"], len(y), len(lengths), flush=True)
    write("cress_" + split + "_paid", rows)
    print("verified", split, len(rows), sum(r["measurements"] for r in rows))


if __name__ == "__main__":
    main(*sys.argv[1:])
