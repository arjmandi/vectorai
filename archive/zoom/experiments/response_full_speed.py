"""Benchmark memory blocks on one head. No answer lookup."""

import sys
from time import perf_counter as clock

from src.bearings_bank import read_doc
from src.response_audit import check
from src.response_full import exact, max_gap
from src.tangent_data import head
from src.velocity_store import check_seals

from .response_io import emit


def run(act):
    check(act in ("pilot", "repeat"))
    check_seals("RESPONSE-FULL-PLAN", "BEARINGS-RANKS")
    q, k, v = [head(read_doc(24, s), 0).astype("d") for s in ("q", "k", "v")]
    base = exact(q[:3], k, v, 3, False)
    out = []
    items = [
        (24, False),
        (41, True),
        (64, False),
        (96, True),
        (96, False),
        (64, True),
        (24, True),
        (41, False),
    ]
    if act == "repeat":
        items.reverse()
    for block, first in items:
        start = clock()
        a, z = exact(q[:1920], k, v, block, first)
        seconds = clock() - start
        check(max_gap(a[:3], base[0]) < 1.0e-11 and max_gap(z[:3], base[1]) < 1.0e-11)
        out.append(
            dict(block=block, normalize_first=int(first), rows=len(a), keys=len(k), seconds=seconds)
        )
        print(block, first, round(seconds, 3), flush=True)
    emit("full_" + act, out, "export")


if __name__ == "__main__":
    run(sys.argv[1])
