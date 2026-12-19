"""Reproducible, source-only observations for every released page and long candidate."""

import sys
from time import perf_counter as clock

import numpy as np

from src.caraway import BASE, records
from src.caraway_features import features, fold, pages
from src.guten import check
from src.tulip import save
from src.velocity_store import check_seals

from .common import write


def target(name):
    return BASE / (name + "-observations.npz")


def acquire(r):
    name = r["shard"]
    blocks = []
    coords = []
    folds = []
    header = None
    for s, _, _ in pages(r):
        keys, cuts, x, point, _ = features(s)
        if header is None:
            header = (keys, cuts)
        check(header == (keys, cuts))
        coords.append(point)
        blocks.append(x)
        folds.append(fold(s["title"]))
    ptr = np.cumsum([0, *map(len, blocks)], dtype="i")
    check(ptr[-1] == int(r["candidates"]) and len(blocks) == int(r["n"]))
    keys, cuts = header
    x = np.concatenate(blocks)
    f = target(name)
    h = save(
        f,
        dict(
            x=x,
            ptr=ptr,
            point=np.concatenate(coords),
            fold=np.asarray(folds, "i"),
            keys=np.asarray(keys),
            cuts=np.asarray(cuts, "i"),
        ),
    )
    return dict(
        shard=name,
        pages=len(blocks),
        candidates=int(ptr[-1]),
        lexical=cuts[0],
        context=cuts[1],
        transport=cuts[2],
        bytes=f.stat().st_size,
        sha=h,
    )


def run(action):
    check(action in ("export", "verify"))
    check_seals(
        "CARAWAY-LOCATE-PLAN", "CARAWAY-SOURCE-CODE", "CARAWAY-SOURCES", "CARAWAY-OBSERVATION-CODE"
    )
    if action == "verify":
        check_seals("CARAWAY-OBSERVATIONS")
    result = []
    for r in records("source"):
        t = clock()
        row = acquire(r)
        result.append(row)
        print(
            row["shard"],
            row["pages"],
            row["candidates"],
            row["bytes"],
            round(clock() - t, 3),
            flush=True,
        )
    if action == "export":
        write("caraway_observations", result)
    else:
        for a, b in zip(result, records("observations"), strict=True):
            check(all(str(v) == b[k] for k, v in a.items()))
    print("verified", action, sum(r["pages"] for r in result), sum(r["candidates"] for r in result))


if __name__ == "__main__":
    run(sys.argv[1])
