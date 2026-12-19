"""Check compact page index against full guard and reconstruct legal cuts."""

import sys
from time import perf_counter as clock

import numpy as np

from src.azalea_scope import Guard
from src.caraway import inputs, original, records
from src.caraway_scope import CUT, ORIGINAL, WIDE, Scope, boundaries, path
from src.guten import check
from src.tulip import save
from src.velocity_store import check_seals

from .common import write


def acquire(r):
    bits = []
    audited = 0
    for i, s in enumerate(inputs(r)):
        w, ids = original(s)
        a = boundaries(w, ids)
        if len(a) and (i % 37 == 0 or (a & CUT).any()):
            g = Guard.make(w)
            narrow = Scope.make(a, "cue")
            wide = Scope.make(a)
            full = Scope.make(a, "sentence")
            check(np.array_equal(g.bounds, narrow.bounds) and np.array_equal(g.cue, narrow.cue))
            check((full.valid <= wide.valid).all() and (wide.valid <= narrow.valid).all())
            ok = g.left == np.arange(len(g.left))
            ok[1:] &= (a & CUT) == 0
            check(np.array_equal(ok, narrow.valid))
            audited += 1
        bits.append(a)
    f = path(r["shard"])
    data = np.concatenate(bits)
    check(len(data) == int(r["visible"]))
    h = save(f, dict(ptr=np.cumsum([0, *map(len, bits)], dtype="i"), bits=data))
    return dict(
        shard=r["shard"],
        pages=len(bits),
        words=len(data),
        audited=audited,
        original=int(np.count_nonzero(data & ORIGINAL)),
        extra=int(np.count_nonzero((data & 6) == WIDE)),
        split=int(np.count_nonzero(data & CUT)),
        bytes=f.stat().st_size,
        sha=h,
    )


def run(action):
    check(action in ("export", "verify"))
    check_seals(
        "CARAWAY-SCOPE-PLAN", "CARAWAY-SOURCE-CODE", "CARAWAY-SOURCES", "CARAWAY-SCOPE-CODE"
    )
    if action == "verify":
        check_seals("CARAWAY-SCOPES")
    data = []
    for r in records("source"):
        t = clock()
        a = acquire(r)
        data.append(a)
        print(a["shard"], a["audited"], a["split"], a["bytes"], round(clock() - t, 3), flush=True)
    if action == "export":
        write("caraway_scope", data)
    else:
        for a, b in zip(data, records("scope"), strict=True):
            check(all(str(v) == b[k] for k, v in a.items()))
    print("verified", action, sum(d["words"] for d in data), sum(d["audited"] for d in data))


if __name__ == "__main__":
    run(sys.argv[1])
