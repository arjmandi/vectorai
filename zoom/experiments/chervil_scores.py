"""Seal direct and augmented models on exactly the same WordPiece observations."""

import sys
from itertools import groupby
from time import perf_counter as clock

import numpy as np

from src.caraway import TEST, TRAIN
from src.chervil import assemble, stream
from src.chervil_store import SourceRows, capture, models, path, public, requests
from src.guten import check
from src.tulip import save
from src.velocity_store import check_seals

from .common import write


def run(which, action):
    check(which in ("val", "eval") and action in ("export", "verify", "check"))
    check_seals(
        "CHERVIL-PLAN",
        "CHERVIL-FIT-PLAN",
        "CHERVIL-CORE",
        "CHERVIL-FITTED",
        "CHERVIL-STORE-CODE",
        "CARAWAY-READ-" + (TRAIN if which == "val" else TEST).upper(),
        "CARAWAY-SCOPES",
        "CARAWAY-OBSERVATIONS",
        "CARAWAY-RANKINGS",
    )
    if action != "export":
        check_seals("CHERVIL-" + which.upper() + "-SCORES")
    if action != "check":
        table = models()
        data = []
        for shard, rows in groupby(stream(which), lambda p: p.shard):
            pending = []
            t = clock()
            for page in rows:
                pending.append((SourceRows.from_page(page), assemble(page)))
                if len(pending) % 250 == 0:
                    print(shard, len(pending), round(clock() - t, 3), flush=True)
            out = capture(table, pending)
            f = path(which, shard)
            h = save(f, out)
            data.append(
                dict(
                    shard=shard,
                    n=len(out["rows"]),
                    parents=len(out["pc"]),
                    guesses=len(out["ps"]),
                    primary=int(out["primary"].sum()),
                    empty=int(np.count_nonzero(np.diff(out["answers"]) == 0)),
                    bytes=f.stat().st_size,
                    sha=h,
                )
            )
            print(shard, len(out["rows"]), len(out["ps"]), round(clock() - t, 3), flush=True)
            del pending, out
        if action == "export":
            write("chervil_" + which + "_scores", data)
        else:
            for a, b in zip(data, public(which + "_scores"), strict=True):
                check(all(str(u) == b[k] for k, u in a.items()))
    n = 0
    for _ in requests(which):
        n += 1
    check(n == (887 if which == "val" else 7830))
    print("verified", which, action, n)


if __name__ == "__main__":
    run(*sys.argv[1:])
