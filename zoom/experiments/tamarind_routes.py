"""Commit rank addresses before comparing them with any held labels."""

import sys

import numpy as np

from src.guten import check
from src.rowan_data import digest
from src.tamarind import read_strings
from src.tamarind_residual import NAMES
from src.tamarind_routes import rank_path, seal_rank, stored, stream
from src.tamarind_search import K
from src.velocity_store import check_seals

from .tamarind_compete import seal
from .tamarind_read import confirm


def lock(part):
    seal()
    check(part in ("tune", "check"))
    check_seals("TAMARIND-COMPETE", "TAMARIND-ROUTES-CORE", "TAMARIND-ROUTES-CODE")
    if part == "check":
        check_seals("TAMARIND-TUNE-COMPETITION")


def run(part, act):
    lock(part)
    check(act in ("export", "verify"))
    save = act == "export"
    bank = read_strings(part)
    n, m = len(bank["query"]), len(bank["doc"])
    f = rank_path(part)
    check(f.exists() != save)
    if save:
        ranked = np.lib.format.open_memmap(f, mode="w+", dtype="u2", shape=(len(NAMES), n, K))
    else:
        check_seals(f"TAMARIND-{part.upper()}-ROUTES")
        ranked = stored(part)
    paid = np.zeros((len(NAMES), n), "i1")
    for start, i, a in stream(part):
        s = np.s_[start : start + len(a), i : i + a.shape[1]]
        paid[s] += 1
        if save:
            ranked[s] = a
        else:
            check(np.array_equal(ranked[s], a))
        if i % 1920 == 0:
            print(part, act, start, i, a.shape)
    check((paid == 1).all())
    if save:
        ranked.flush()
    name = "tamarind_residual_" + part + "_"
    confirm(name + "columns", seal_rank(ranked, m), save)
    confirm(
        name + "rank",
        [dict(part=part, n=n, m=m, methods=len(NAMES), bytes=f.stat().st_size, sha=digest(f))],
        save,
    )
    stored(part)
    print("verified", part, act, ranked.shape)


if __name__ == "__main__":
    run(*sys.argv[1:])
