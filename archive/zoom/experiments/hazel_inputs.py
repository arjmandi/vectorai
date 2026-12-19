"""Write only the original textual openings. No answer key is needed here."""

import sys
from time import perf_counter as clock

import numpy as np

from src.azalea import shortlist
from src.guten import Shelf
from src.hazel import (
    HOME,
    MAX,
    Tree,
    input_file,
    merge,
    prefill,
    read_file,
    tail,
    targets,
    tokenizer,
    write_file,
)
from src.petal import check
from src.sumac_data import table
from src.tulip import COUNTS
from src.velocity_store import check_seals

from .common import write
from .guten_capture import load
from .guten_data import catalog, inputs


def build(t, m):
    stamp, d = load(m)
    book = inputs(m)
    shelf = Shelf.build(book.chunks)
    keep = shortlist(d)
    check(keep.shape == (30, 8))
    rows = []
    for i, question in enumerate(book.questions):
        source = [
            (*(int(d[key][i, j]) for key in ("parent", "lo", "hi")), h)
            for h, j in enumerate(keep[i])
        ]
        pieces = [(p, a, b, r, shelf.cut(p, a, b)) for p, a, b, r in merge(source)]
        positions = {j for _, a, b, r in source for j in range(a, b)}
        ids = prefill(t, question, pieces)
        labels = targets(t, pieces)
        check(set(labels[:, 0]) == positions and len(labels) == len(positions))
        for row in labels[[0, len(labels) // 2, -1]]:
            tail(t, pieces, row)
        rows.append((ids, pieces, labels.tolist()))
    return stamp["book"]["sha"], rows


def summary(rows):
    n = 0
    start = 0
    singles = np.zeros(MAX, int)
    parents = arcs = longest = maximum = 0
    for ids, _pieces, z in rows:
        a = np.array(z, "i")
        n += len(a)
        start += len(ids)
        longest = max(longest, len(ids))
        tree = Tree.make(a[:, 6:])
        singles += (tree.resolution()[:, 1:] == 1).sum(0)
        parents += len(tree.parents())
        arcs += len(tree.tokens) - 1
        maximum = max(maximum, len(tree.parents()))
    return dict(
        prompts=len(rows),
        pieces=sum(len(r[1]) for r in rows),
        words=n,
        prefill=start,
        longest=longest,
        parents=parents,
        arcs=arcs,
        maximum=maximum,
        **{"unique_" + str(j + 1): int(k) for j, k in enumerate(singles)},
    )


def run(stage, action):
    check(stage in (*COUNTS, "pilot") and action in ("export", "verify"))
    check_seals(
        "HAZEL-PLAN", "HAZEL-CORE", "HAZEL-INPUT-CODE", "GUTEN-DATA", "AZALEA-CORE", "GUTEN-CAPTURE"
    )
    if action == "verify":
        check_seals("HAZEL-" + stage.upper() + "-INPUTS")
    HOME.mkdir(exist_ok=True, parents=True)
    t = tokenizer()
    rows = []
    for m in catalog("train" if stage == "pilot" else stage):
        start = clock()
        key, d = build(t, m)
        f = input_file(m["book"])
        check(f.exists() or action == "export")
        h = write_file(m["book"], d)
        facts = summary(read_file(m["book"], h))
        rows.append(
            dict(
                split=stage,
                book=m["book"],
                input=m["input"],
                base=key,
                **facts,
                size=f.stat().st_size,
                sha=h,
            )
        )
        print(
            stage,
            action,
            len(rows),
            m["book"],
            facts["words"],
            facts["prefill"],
            facts["parents"],
            round(clock() - start, 3),
            flush=True,
        )
        if stage == "pilot":
            break
    stem = "hazel_" + stage + "_inputs"
    if action == "export":
        write(stem, rows)
    check(len(rows) == (1 if stage == "pilot" else COUNTS[stage]))
    check(table(stem) == [{k: str(v) for k, v in row.items()} for row in rows])
    print(
        "verified",
        stage,
        action,
        len(rows),
        sum(r["words"] for r in rows),
        sum(r["size"] for r in rows),
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
