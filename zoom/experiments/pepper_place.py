"""Seal source-only layouts and the work of checking reachability."""

import hashlib
import sys
from time import perf_counter as clock

import numpy as np

from src.data import CACHE
from src.guten import check
from src.pepper import COUNTS, NAMES, place
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write
from .fennel_choose import public
from .saffron_choices import saved
from .tarragon_place import inputs
from .tarragon_resolution import spaces


def path(part):
    check(part in ("val", "eval"))
    return CACHE / "caraway" / ("pepper-" + part + ".npz")


def read(part):
    check_seals("PEPPER-" + part.upper() + "-VIEWS")
    (r,) = public("pepper_" + part + "_views")
    check(digest(path(part)) == r["sha"])
    with np.load(path(part)) as f:
        check(tuple(f["names"]) == NAMES)
        return f["views"]


def run(part, act):
    check(part in ("val", "eval") and act in ("export", "verify", "pilot"))
    check_seals(
        "PEPPER-PLAN",
        "PEPPER-PATH-PLAN",
        "PEPPER-CORE",
        "PEPPER-PLACE-CODE",
        "SAFFRON-CORE",
        "TARRAGON-TRAINED-" + part.upper() + "-PATHS",
    )
    if act == "verify":
        check_seals("PEPPER-" + part.upper() + "-VIEWS")
    if act == "pilot":
        check(part == "val")
    start = clock()
    book, _ = saved(part)
    old = book[:, 0].copy()
    del book
    issued = inputs("trained", part)[1]
    n = len(issued) if act != "pilot" else 24
    z = np.full((n, len(NAMES), 3, 3, 2), -1, "i")
    bill = np.zeros((len(NAMES), len(COUNTS)), "d")
    t = clock()
    for j, (e, s) in enumerate(spaces("trained", part)):
        z[j], c = place(e, s, old[j], issued[j])
        bill += c
        if j == 0 or (j + 1) % 100 == 0 or j + 1 == n:
            print(part, j + 1, len(NAMES), round(clock() - t, 3), flush=True)
        if j + 1 == n:
            break
    check(j + 1 == n and np.isfinite(bill).all())
    if act == "pilot":
        return
    elapsed = clock() - t
    check(act != "verify" or path(part).exists())
    h = save(path(part), dict(names=np.asarray(NAMES), views=z))
    record = dict(
        part=part,
        n=n,
        methods=len(NAMES),
        paths=n * len(NAMES),
        seconds=elapsed,
        total=clock() - start,
        bytes=path(part).stat().st_size,
        sha=h,
        bill=hashlib.sha256(bill.tobytes()).hexdigest(),
    )
    details = [
        dict(part=part, name=k, n=n, **dict(zip(COUNTS, r, strict=True)))
        for k, r in zip(NAMES, bill, strict=True)
    ]
    stem = "pepper_" + part + "_"
    if act == "export":
        write(stem + "cost", details)
        write(stem + "views", [record])
    check(public(stem + "cost") == [{k: str(v) for k, v in row.items()} for row in details])
    (row,) = public(stem + "views")
    check(all(str(v) == row[k] for k, v in record.items() if k not in ("seconds", "total")))
    print("verified", part, act, h, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
