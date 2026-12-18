"""Commit every view and its word budget without loading answer annotations."""

import hashlib
import sys
from time import perf_counter as clock

import numpy as np

from src import borage
from src.data import CACHE
from src.guten import check
from src.tarragon_place import CASETAGS, FIELDS, NAMES, place
from src.tulip import digest, save
from src.velocity_store import check_seals

from . import chervil_decide
from .common import write
from .fennel_choose import accepted, public
from .tarragon_resolution import spaces


def base(mode, part):
    check(mode in ("original", "trained") and part in ("val", "eval"))
    return "tarragon_" + mode + "_" + part


def path(mode, part):
    return CACHE / (base(mode, part) + "_placements.npz")


def read(mode, part):
    f = path(mode, part)
    check(digest(f) == public(base(mode, part) + "_paths")[0]["sha"])
    with np.load(f) as z:
        check(tuple(z["names"]) == NAMES)
        return z["views"]


def inputs(mode, part):
    lib = chervil_decide if mode == "original" else borage
    d = lib.from_file(part)
    return d["choices"], accepted(d, lib.thresholds())


def generate(mode, part):
    raw, issued = inputs(mode, part)
    n = len(issued)
    check(n == (887 if part == "val" else 7830))
    views = np.empty((n, len(NAMES), 3, 3, 2), "i")
    stats = np.empty((n, len(CASETAGS), len(FIELDS)), "d")
    t = clock()
    for j, ((e, s), r, a) in enumerate(zip(spaces(mode, part), raw, issued, strict=True)):
        views[j], stats[j] = place(e, s, r, a)
        if (j + 1) % 100 == 0:
            print(mode, part, j + 1, round(clock() - t, 3), flush=True)
    check(np.isfinite(stats).all() and (stats >= 0).all())
    f = path(mode, part)
    h = save(f, dict(names=np.asarray(NAMES), views=views))
    receipt = dict(
        mode=mode,
        part=part,
        n=n,
        scores=len(CASETAGS),
        views=len(NAMES),
        bytes=f.stat().st_size,
        sha=h,
        stats=hashlib.sha256(stats).hexdigest(),
    )
    rows = []
    for j, k in enumerate(CASETAGS):
        for i, col in enumerate(FIELDS):
            x = stats[:, j, i]
            rows.append(
                dict(
                    mode=mode,
                    part=part,
                    name=k,
                    metric=col,
                    n=n,
                    total=x.sum(),
                    mean=x.mean(),
                    p95=np.quantile(x, 0.95),
                    maximum=x.max(),
                )
            )
    return [receipt], rows


def run(mode, part, action):
    name = base(mode, part)
    check(action in ("export", "verify"))
    old = mode == "original"
    reader = "CHERVIL" if old else "BORAGE"
    check_seals(
        "TARRAGON-PLAN",
        "TARRAGON-SPACE-PLAN",
        "TARRAGON-CORE",
        "TARRAGON-PLACE-PLAN",
        "TARRAGON-PLACE-CODE",
        "TARRAGON-RESOLUTION-CODE",
        "SORREL-ORDER-CODE",
        "ANISE-PATH-CODE",
        "FENNEL-CORE",
        "FENNEL-CHOOSE-CODE",
        reader + "-" + part.upper() + "-CHOICES",
        reader + "-" + part.upper() + "-SCORES",
        "CHERVIL-SELECTED" if old else "BORAGE-VAL-QA",
    )
    if not old:
        check_seals("BORAGE-SCORE-CODE", "CUMIN-READ-CODE")
    if action == "verify":
        check_seals(name.replace("_", "-").upper() + "-PATHS")
    h, v = generate(mode, part)
    for k, data in (("paths", h), ("cost", v)):
        key = name + "_" + k
        if action == "export":
            write(key, data)
        check(public(key) == [{k: str(v) for k, v in row.items()} for row in data])
    print("verified", mode, part, action, h[0]["sha"])


if __name__ == "__main__":
    run(*sys.argv[1:])
