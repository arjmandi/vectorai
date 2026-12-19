"""Supervised targets for a one-pass, many-relation writer."""

import sys
from array import array
from collections import Counter
from time import perf_counter

import numpy as np

from src.fact_codec import encode

from .common import write
from .fact_data import WORK, article_records


def prepare(split):
    t0 = perf_counter()
    totals = Counter(
        articles=0,
        terms=0,
        sentences=0,
        found=0,
        dropped=0,
        imprecise=0,
        limit=0,
        unlabeled=0,
        groups=0,
    )
    ptr = [0]
    indices = array("i")
    ids = array("H")
    flags = array("B")
    sent = array("h")
    digests = []
    for h, t, lines, values in article_records(split):
        v = encode(t, lines)
        examples, good, missed, partial = v.labels(values)
        doc = len(ptr) - 1
        for r, i, j in examples:
            indices.extend((doc, r, i, j))
        digests.append(h)
        ids.frombytes(v.ids.tobytes())
        flags.frombytes(v.shape.tobytes())
        sent.frombytes(v.line.tobytes())
        ptr.append(len(ids))
        totals.update(
            articles=1,
            terms=len(v.ids),
            sentences=len(lines),
            found=good,
            dropped=missed,
            imprecise=partial,
            limit=int(len(v.ids) == 512),
            unlabeled=int(not examples),
            groups=len(values),
        )
        if doc and doc % 20000 == 0:
            print(split, doc, round(perf_counter() - t0, 3), flush=True)
    np.savez(
        WORK / f"tokens-{split}.npz",
        ptr=np.asarray(ptr, dtype="i"),
        ids=np.frombuffer(ids, "H"),
        flags=np.frombuffer(flags, "B"),
        lines=np.frombuffer(sent, "h"),
        targets=np.frombuffer(indices, "i").reshape(-1, 4),
        digests=np.asarray(digests, dtype="S64"),
    )
    out = dict(split=split, **totals, seconds=perf_counter() - t0)
    write(f"fact_{split}_tokens", [out])
    print(out, flush=True)


if __name__ == "__main__":
    for split in sys.argv[1:]:
        prepare(split)
