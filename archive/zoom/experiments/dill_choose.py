"""Commit literal focus addresses with no access to the targets."""

import sys
from time import perf_counter as clock

import numpy as np

from src.data import CACHE, RESULTS
from src.dill import TAGS, Source
from src.guten import Shelf, check
from src.poppy_store import graph, inventory
from src.tulip import save
from src.velocity_store import check_seals

from .common import tokens, write
from .guten_data import inputs
from .poppy_inputs import bundle

BASE = CACHE / "dill"


def path(book):
    return BASE / (str(book) + ".npz")


def run(action):
    check(action in ("export", "verify"))
    check_seals(
        "DILL-PLAN",
        "DILL-CORE",
        "DILL-CHOOSE-CODE",
        "POPPY-INPUT-CODE",
        "AZALEA-SCOPE-CODE",
        "POPPY-STORE-CODE",
    )
    BASE.mkdir(exist_ok=True)
    records = []
    for j, (r, (m, _, cases, _, rate, seconds)) in enumerate(
        zip(inventory("test"), bundle("test"), strict=True)
    ):
        check(r["book"] == m["book"])
        start = clock()
        src = Source.make(Shelf.build(inputs(m).chunks), tokens)
        layout, _, _, _ = graph(r, False)
        groups = []
        mask = []
        for i, c in enumerate(cases):
            check(np.array_equal(layout.index[i], c.graph.index))
            loc, alive = src.propose(c, tokens(c.question), i == 0)
            groups.append(loc)
            mask.append(alive)
        loc = np.vstack(groups)
        connected = np.concatenate(mask)
        check(loc.shape == (layout.ptr[-1], len(TAGS), 2) and len(connected) == len(loc))
        f = path(m["book"])
        if action == "verify":
            check(f.exists())
        sha = save(f, dict(tags=TAGS, index=layout.index, loc=loc, alive=connected))
        records.append(
            dict(
                book=m["book"],
                input=r["sha"],
                nodes=len(loc),
                choices=loc.shape[1],
                paths=int(connected.sum()),
                extra_calls=rate["physical"] - rate["blank_calls"],
                setup=seconds,
                seconds=clock() - start,
                bytes=f.stat().st_size,
                sha=sha,
            )
        )
        if (j + 1) % 5 == 0:
            print(j + 1, m["book"], len(loc), flush=True)
    if action == "export":
        check(not (RESULTS / "dill_choices.csv").exists())
        write("dill_choices", records)
    else:
        import csv

        with (RESULTS / "dill_choices.csv").open() as f:
            for a, b in zip(records, csv.DictReader(f), strict=True):
                check(all(str(x) == b[k] for k, x in a.items() if k not in ("seconds", "setup")))
    print(action, len(records), sum(t["nodes"] for t in records))


if __name__ == "__main__":
    run(sys.argv[1])
