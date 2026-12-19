"""Score planned paths and replay comparisons from anonymous title totals."""

import sys

import numpy as np

from src.anise import POLICY
from src.anise_labels import gather
from src.anise_stats import describe, pack, pairs, selected
from src.chervil_store import requests
from src.data import RESULTS
from src.guten import check
from src.velocity_store import check_seals

from .anise_choose import from_paths
from .chervil_decide import from_file, thresholds
from .common import write
from .fennel_choose import accepted, from_saved, public


def build(which):
    issued = accepted(from_file(which), thresholds())
    data = gather(which, requests(which), from_paths(which), from_saved(which), issued)
    with np.load(RESULTS / ("fennel_" + which + "_display.npz")) as z:
        return pack(data, dict(z), which)


def grade(which, action, builder, stem="anise"):
    f = RESULTS / (stem + "_" + which + "_stats.npz")
    if action != "replay":
        known = builder(which)
        if action == "export":
            np.savez_compressed(f, **known)
    with np.load(f) as z:
        d = dict(z)
    if action != "replay":
        check(set(d) == set(known) and all(np.array_equal(known[k], v) for k, v in d.items()))
    if which == "val":
        chosen = selected(d)
        parts = (which,)
    else:
        chosen = {r["schedule"]: POLICY.index(r["name"]) for r in public(stem + "_selected")}
        parts = ("eval", "familiar", "other")
    rows = []
    tests = []
    for part in parts:
        rows += describe(d, part, chosen)
        tests += pairs(d, part, chosen)
        print(part, len(rows), len(tests), flush=True)
    records = {which + "_screens": rows, which + "_paired": tests}
    if which == "val":
        records["selected"] = [
            dict(
                schedule=k,
                name=POLICY[h],
                total=sum(r["text"] for r in rows if r["policy"] == POLICY[h]),
                possible=sum(r["n"] for r in rows if r["policy"] == POLICY[h]),
            )
            for k, h in chosen.items()
        ]
    for suffix, data in records.items():
        name = stem + "_" + suffix
        if action == "export":
            write(name, data)
        check(public(name) == [{k: str(v) for k, v in row.items()} for row in data])
    print("verified", which, action, len(rows), len(tests))


def run(which, action):
    check(which in ("val", "eval") and action in ("export", "replay", "verify"))
    check_seals(
        "ANISE-PLAN",
        "ANISE-PATH-PLAN",
        "ANISE-GRADE-CODE",
        "ANISE-PATH-CODE",
        "ANISE-" + which.upper() + "-PATHS",
        "FENNEL-GRADE-CODE",
        "FENNEL-" + ("SELECTED" if which == "val" else "GRADED"),
    )
    if which == "eval":
        check_seals("ANISE-SELECTED")
    if action != "export":
        check_seals("ANISE-" + ("SELECTED" if which == "val" else "GRADED"))
    grade(which, action, build)


if __name__ == "__main__":
    run(*sys.argv[1:])
