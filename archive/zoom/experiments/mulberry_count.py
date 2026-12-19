"""Verify the physical source support independently of questions and answer labels."""

import hashlib
import sys
import time
from collections import Counter

import numpy as np

from src.chervil import stream
from src.guten import check
from src.mulberry import PIECES, Page, counts
from src.sumac_data import table
from src.tarragon_stats import SIZES
from src.velocity_store import check_seals

from .common import write


def receipts(part):
    check(part in ("val", "eval"))
    check_seals(
        "MULBERRY-PLAN",
        "MULBERRY-CORE",
        "MULBERRY-COUNT-CODE",
        "CARAWAY-SOURCES",
        "CARAWAY-SCOPES",
        "CARAWAY-OBSERVATIONS",
        "CARAWAY-RANKINGS",
        "CARAWAY-READ-" + ("TRAIN" if part == "val" else "VALIDATION"),
    )


def stamp(m, p, page):
    m.update(f"{p.shard}:{p.j}:{len(p.ids)}:{len(page.windows)}\n".encode())
    for z in (page.ids, page.costs, page.windows):
        m.update(np.asarray(z, "<i8").tobytes())


def count(part):
    start = time.perf_counter()
    m = hashlib.sha256()
    rows = [Counter() for _ in PIECES]
    n = SIZES[part][0]
    for i, p in enumerate(stream(part), 1):
        a = Page.from_reader(p)
        stamp(m, p, a)
        for group, row in zip(rows, counts(a, i % 97 == 1 or i == n), strict=True):
            group.update({k: v for k, v in row.items() if k != "pieces"})
        if i % 500 == 0:
            print("counted", part, i, round(time.perf_counter() - start, 3), flush=True)
    check(i == n)
    print("seconds", part, round(time.perf_counter() - start, 3), flush=True)
    return [
        dict(part=part, pieces=limit, n=n, **r, sources=m.hexdigest())
        for limit, r in zip(PIECES, rows, strict=True)
    ]


def run(part, action):
    check(action in ("export", "verify"))
    receipts(part)
    if action == "verify":
        check_seals("MULBERRY-" + part.upper() + "-COUNTS")
    rows = count(part)
    f = "mulberry_" + part + "_counts"
    if action == "export":
        write(f, rows)
    check(table(f) == [{k: str(v) for k, v in r.items()} for r in rows])
    print("reconstructed", part, action, rows[0]["n"], rows[0]["sources"])


if __name__ == "__main__":
    run(*sys.argv[1:])
