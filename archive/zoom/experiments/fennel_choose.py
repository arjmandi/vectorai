"""Issue nested and direct screens for every question before loading any labels."""

import csv
import sys
from time import perf_counter as clock

import numpy as np

from src.caraway import BASE
from src.chervil_field import NULL
from src.chervil_store import requests
from src.data import RESULTS
from src.fennel import NAMES, POLICIES, audit, pack, panels
from src.guten import check
from src.tulip import digest, save
from src.velocity_store import check_seals

from .chervil_decide import from_file, thresholds
from .common import write


def public(name):
    with (RESULTS / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def path(which, stem="fennel"):
    return BASE / (stem + "-" + which + "-views.npz")


def from_saved(which, stem="fennel"):
    f = path(which, stem)
    check(digest(f) == public(stem + "_" + which + "_views")[0]["sha"])
    with np.load(f) as z:
        check(tuple(z["policies"]) == NAMES)
        return z["views"]


def accepted(d, threshold):
    use = np.where(d["scores"] >= threshold, d["choices"], NULL)
    if "issued" in d:
        check(np.array_equal(use, d["issued"]))
    return use


def prescribe(which, stream, d, issued, stem="fennel"):
    start = clock()
    n = len(issued)
    out = np.full((n, len(POLICIES), 3, 3, 2), -1, "i")
    total = 0
    count = 0
    for j, (e, raw, given) in enumerate(zip(stream, d["choices"], issued, strict=True)):
        decisions, ledger = panels(e, raw, given)
        out[j] = pack(decisions)
        audit(out[j], e.ids, ledger["wide"].scope, ledger["cue"].scope)
        count += len(e.src)
        total += len(e.w)
        if (j + 1) % 250 == 0:
            print(stem, which, j + 1, count, round(clock() - start, 3), flush=True)
    check(n == (887 if which == "val" else 7830))
    h = save(path(which, stem), dict(policies=np.asarray(NAMES), views=out))
    return dict(
        part=which,
        n=n,
        words=total,
        reads=count,
        policies=len(POLICIES),
        nested=sum(p.nested for p in POLICIES),
        controls=sum(p.control for p in POLICIES),
        candidates=sum(p.candidate for p in POLICIES),
        sha=h,
    )


def run(which, action):
    check(which in ("val", "eval") and action in ("export", "verify"))
    check_seals(
        "CHERVIL-SELECTED",
        "CHERVIL-" + which.upper() + "-CHOICES",
        "CHERVIL-" + which.upper() + "-SCORES",
        "FENNEL-PLAN",
        "FENNEL-PLACEMENT-PLAN",
        "FENNEL-CORE",
        "FENNEL-CHOOSE-CODE",
    )
    if action == "verify":
        check_seals("FENNEL-" + which.upper() + "-CHOICES")
    d = from_file(which)
    issued = accepted(d, thresholds())
    result = prescribe(which, requests(which), d, issued)
    name = "fennel_" + which + "_views"
    if action == "export":
        write(name, [result])
    check({k: str(v) for k, v in result.items()} == public(name)[0])
    from_saved(which)
    print("verified", which, action, result["n"], result["policies"], result["reads"])


if __name__ == "__main__":
    run(*sys.argv[1:])
