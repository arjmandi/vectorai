"""Recount answer-span adaptation, retaining all supplied contexts."""

import sys

import numpy as np

from src.cumin_pair import GROUPS, evaluate, report, restore_titles
from src.cumin_train import read_rows
from src.data import RESULTS
from src.guten import check
from src.tulip import save
from src.velocity_store import check_seals

from .common import write


def run(action):
    check(action in ("groups", "confirm", "export", "verify", "replay"))
    check_seals(
        "CUMIN-PAIR-PLAN", "CUMIN-PAIR-CODE", "CUMIN-INPUTS", "CUMIN-INPUT-CODE", "CUMIN-TRAIN-CODE"
    )
    if action in ("groups", "confirm"):
        if action == "confirm":
            check_seals("CUMIN-TITLES")
        d = restore_titles()
        h = save(GROUPS, d)
        item = dict(
            n=len(d["idx"]), titles=len(np.unique(d["title"])), cropped=int(d["crop"].sum()), sha=h
        )
        if action == "groups":
            write("cumin_title_check", [item])
        check(read_rows("title_check")[0] == {k: str(v) for k, v in item.items()})
        print("verified", action, item)
        return
    check_seals("CUMIN-TITLES", "CUMIN-TRAINED")
    if action != "export":
        check_seals("CUMIN-PAIRED")
    f = RESULTS / "cumin_titles.npz"
    if action != "replay":
        known = evaluate()
        if action == "export":
            np.savez_compressed(f, **known)
    with np.load(f) as z:
        totals = dict(z)
    if action != "replay":
        check(
            set(totals) == set(known)
            and all(np.array_equal(known[k], v) for k, v in totals.items())
        )
    rows = report(totals)
    if action == "export":
        write("cumin_paired", rows)
    check(read_rows("paired") == [{k: str(v) for k, v in row.items()} for row in rows])
    print("verified", action, len(rows), rows[8])


if __name__ == "__main__":
    run(sys.argv[1])
