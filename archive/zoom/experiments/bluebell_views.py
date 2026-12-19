"""Commit nested positions from public passage/question pairs before any answer scoring."""

from collections import Counter
from hashlib import sha256

import numpy as np

from src.bluebell import LEVELS, paths
from src.guten import check
from src.lilac import SPLITS, signature
from src.velocity_store import check_seals

from .common import write
from .lilac_inputs import requests


def inspect(part, rows):
    counters = [Counter() for _ in LEVELS]
    commits = [sha256() for _ in LEVELS]
    distinct = 0
    for item in rows:
        views = paths(item)
        distinct += len({t.bits for t in views})
        previous = None
        for j, t in enumerate(views):
            counts = counters[j]
            token = np.array([t.limit, len(t.spans), *(p for v in t.spans for p in v)], dtype="<i4")
            commits[j].update(token.tobytes())
            counts.update(
                n=1,
                words=t.count,
                pieces=len(t.bits),
                units=len(t.sections),
                cues=t.cues,
                omitted=views[-1].cues - t.cues,
                missing=int(views[-1].cues > t.cues),
                blank=int(not t.bits),
                full=int(t.bits == (item.passage,)),
                repeated=int(t.bits == previous),
            )
            previous = t.bits
    h = signature(rows)
    check(sum(z["n"] - z["repeated"] for z in counters) == distinct)
    return [
        dict(
            part=part,
            width=k,
            **counters[i],
            distinct=distinct,
            signature=h,
            coordinates=commits[i].hexdigest(),
        )
        for i, k in enumerate(LEVELS)
    ]


def main():
    check_seals("BLUEBELL-PLAN", "BLUEBELL-VIEWS-CODE", "AZALEA-SCOPE-CODE", "LILAC-INPUTS")
    results = []
    for part in SPLITS:
        rows = inspect(part, requests(part))
        print(part, rows[0]["distinct"], rows[-1]["full"])
        results.extend(rows)
    write("bluebell_views", results)


if __name__ == "__main__":
    main()
