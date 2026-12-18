"""Train only on the four fitting blocks and re-create every parameter in a new process."""

import sys
from time import perf_counter as clock

import numpy as np

from src.guten import check
from src.rowan_data import digest
from src.tamarind import DEPTHS, POOLS
from src.tamarind_fit import checkpoint, hashes, ingredients, reopen, solve
from src.tamarind_search import MENU, NAMES
from src.velocity_store import check_seals

from .tamarind_read import confirm, seal


def lock():
    seal()
    check_seals(
        *[
            "TAMARIND-" + s
            for s in (
                "PILOT",
                "RECORD",
                "AUDIT",
                "SEARCH-PLAN",
                "SEARCH-CORE",
                "FIT-CORE",
                "FIT-CODE",
            )
        ]
    )


def run(act):
    check(act in ("export", "verify"))
    lock()
    if act == "verify":
        check_seals("TAMARIND-FIT")
    save = act == "export"
    args, inputs = ingredients()
    check(len(set(NAMES)) == len(MENU) == 636)
    names = [
        dict(name=p.name, depth=p.depth, pool=p.pool, head=p.head, lex=p.lex, early=int(p.early))
        for p in MENU
    ]
    confirm("tamarind_training", inputs, save)
    confirm("tamarind_menu", names, save)
    stamps, stats = [], []
    for d in DEPTHS:
        for p in POOLS:
            t = clock()
            params, rows = solve(args, d, p)
            path = checkpoint(d, p)
            if save:
                with path.open("xb") as f:
                    np.savez(f, **params)
            fresh = dict(
                depth=d,
                pool=p,
                arrays=len(params),
                bytes=path.stat().st_size,
                sha=digest(path),
                values=hashes(params),
            )
            earlier = reopen(fresh)
            check(
                set(params) == set(earlier)
                and all(np.array_equal(earlier[k], x) for k, x in params.items())
            )
            stamps.append(fresh)
            stats.extend(dict(depth=d, pool=p, **row) for row in rows)
            print("trained", d, p, len(params), round(clock() - t, 3), flush=True)
    confirm("tamarind_fit", stamps, save)
    confirm("tamarind_solver", stats, save)


if __name__ == "__main__":
    run(*sys.argv[1:])
