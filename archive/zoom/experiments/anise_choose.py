"""Frozen, label-free nested path selection and additive upper bounds."""

import sys
from time import perf_counter as clock

import numpy as np

from src.anise import CASES, POLICY, screens
from src.caraway import BASE
from src.chervil_store import requests
from src.guten import check
from src.tulip import digest, save
from src.velocity_store import check_seals

from .chervil_decide import from_file, thresholds
from .common import write
from .fennel_choose import accepted, from_saved, public


def path(which, stem="anise"):
    return BASE / (stem + "-" + which + "-paths.npz")


def from_paths(which, stem="anise"):
    f = path(which, stem)
    check(digest(f) == public(stem + "_" + which + "_paths")[0]["sha"])
    with np.load(f) as z:
        check(tuple(z["policy"]) == POLICY)
        return z["views"]


def compute(which, stream, prev, d, issued, stem="anise"):
    n = len(issued)
    out = np.full((n, len(POLICY), 3, 6, 2), -1, "i")
    utility = np.empty((n, len(CASES), 4, 3))
    audit = np.empty((n, len(CASES), 3), "i")
    start = clock()
    for i, (e, pri, raw, x) in enumerate(zip(stream, prev, d["choices"], issued, strict=True)):
        out[i], utility[i], audit[i] = screens(e, raw, x, pri)
        if (i + 1) % 100 == 0:
            print(stem, which, i + 1, round(clock() - start, 3), flush=True)
    check(n == (887 if which == "val" else 7830))
    h = save(
        path(which, stem), dict(policy=np.array(POLICY), views=out, utility=utility, audit=audit)
    )
    meta = dict(part=which, n=n, calibrations=len(CASES), policies=len(POLICY), sha=h)
    rows = []
    for j, c in enumerate(CASES):
        scores = utility[:, j].sum(2)
        f, free, back, joint = scores.sum(axis=0)
        closed = np.abs(scores[:, 1] - scores[:, 3]) <= 1.0e-9
        check(joint >= max(f, back) - n * 1.0e-9 and free >= joint - n * 1.0e-9)
        rows.append(
            dict(
                part=which,
                case=c.name,
                n=n,
                forward=f / n,
                back=back / n,
                joint=joint / n,
                upper=free / n,
                room=(free - f) / n,
                improved=(joint - f) / n,
                remaining=(free - joint) / n,
                certified=int(closed.sum()),
                independent_nested=int(audit[:, j, 2].sum()),
                new_order=int((audit[:, j, 0] > 0).sum()),
                calls=int(audit[:, j, 1].sum()),
                **{"order" + str(k): int((audit[:, j, 0] == k).sum()) for k in range(12)},
            )
        )
    return meta, rows


def run(which, action):
    check(which in ("val", "eval") and action in ("export", "verify"))
    check_seals(
        "ANISE-PLAN",
        "ANISE-PATH-PLAN",
        "ANISE-PATH-CODE",
        "FENNEL-CORE",
        "FENNEL-CHOOSE-CODE",
        "FENNEL-" + which.upper() + "-CHOICES",
        "CHERVIL-SELECTED",
        "CHERVIL-" + which.upper() + "-CHOICES",
    )
    if action == "verify":
        check_seals("ANISE-" + which.upper() + "-PATHS")
    d = from_file(which)
    issued = accepted(d, thresholds())
    meta, rows = compute(which, requests(which), from_saved(which), d, issued)
    for suffix, data in (("paths", [meta]), ("utility", rows)):
        name = "anise_" + which + "_" + suffix
        if action == "export":
            write(name, data)
        check(public(name) == [{k: str(v) for k, v in x.items()} for x in data])
    print("verified", which, action, meta)


if __name__ == "__main__":
    run(*sys.argv[1:])
