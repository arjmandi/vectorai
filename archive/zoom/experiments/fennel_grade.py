"""Evaluate the sealed screens. Replay all comparisons from anonymous title totals."""

import sys

import numpy as np

from src.chervil_store import requests
from src.data import RESULTS
from src.fennel import NAMES
from src.fennel_labels import gather
from src.fennel_stats import choose, describe, pack, pairs
from src.guten import check
from src.velocity_store import check_seals

from .chervil_decide import from_file, thresholds
from .common import write
from .fennel_choose import accepted, from_saved, public


def build(which):
    issued = accepted(from_file(which), thresholds())
    return pack(*gather(which, requests(which), from_saved(which), issued))


def grade(which, action, builder, stem="fennel"):
    f = RESULTS / (stem + "_" + which + "_display.npz")
    if action != "replay":
        known = builder(which)
        if action == "export":
            np.savez_compressed(f, **known)
    with np.load(f) as z:
        data = dict(z)
    if action != "replay":
        check(set(data) == set(known) and all(np.array_equal(v, known[k]) for k, v in data.items()))
    if which == "val":
        primary = choose(data)
        groups = ["val"]
    else:
        primary = NAMES.index(public(stem + "_selection")[0]["primary"])
        groups = ["eval", "familiar", "other"]
    total, paired = [], []
    for part in groups:
        total += describe(part, data, primary)
        paired += pairs(data, part, primary)
        print(part, NAMES[primary], len(total), len(paired), flush=True)
    results = {which + "_screens": total, which + "_paired": paired}
    if which == "val":
        summary = [r for r in total if r["primary"]]
        results["selection"] = [
            dict(
                primary=NAMES[primary],
                n=summary[0]["n"],
                hits=sum(v["text"] for v in summary),
                total=sum(v["n"] for v in summary),
                mean=np.mean([v["coverage"] for v in summary]),
            )
        ]
    for key, rows in results.items():
        name = stem + "_" + key
        if action == "export":
            write(name, rows)
        check(public(name) == [{k: str(v) for k, v in row.items()} for row in rows], name)
    print("verified", which, action, NAMES[primary], len(total), len(paired))


def run(which, action):
    check(which in ("val", "eval") and action in ("export", "replay", "verify"))
    check_seals(
        "CHERVIL-SELECTED",
        "FENNEL-PLAN",
        "FENNEL-PLACEMENT-PLAN",
        "FENNEL-CORE",
        "FENNEL-CHOOSE-CODE",
        "FENNEL-GRADE-CODE",
        "FENNEL-" + which.upper() + "-CHOICES",
    )
    if action != "export":
        check_seals("FENNEL-" + ("SELECTED" if which == "val" else "GRADED"))
    if which == "eval" and action != "replay":
        check_seals("FENNEL-SELECTED", "CARAWAY-LOCK-PLAN", "CARAWAY-EVAL-PREDICTIONS")
    grade(which, action, build)


if __name__ == "__main__":
    run(*sys.argv[1:])
