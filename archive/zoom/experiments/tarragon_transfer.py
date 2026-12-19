"""Transfer the entire screen menu using only source observations and sealed answers."""

import hashlib
import sys
from time import perf_counter as clock

import numpy as np

from src.ginger import HOME, N, load_np
from src.ginger_choose import frozen, requests
from src.ginger_read import MODES, observations
from src.guten import check
from src.tarragon import Space
from src.tarragon_place import CASETAGS, FIELDS, NAMES, place
from src.tulip import save
from src.velocity_store import check_seals

from .common import write
from .fennel_choose import public


def path(mode):
    check(mode in MODES)
    return HOME / ("tarragon-" + mode + ".npz")


def published(mode):
    record = public("tarragon_" + mode + "_english")[0]
    d = load_np(path(mode), record["sha"])
    check(tuple(d["names"]) == NAMES and d["views"].shape == (N, len(NAMES), 3, 3, 2))
    return d["views"]


def run(mode, action):
    check(mode in MODES and action in ("export", "verify"))
    base = "tarragon_" + mode + "_english"
    prefix = "GINGER-" + mode.upper()
    check_seals(
        "TARRAGON-TRANSFER-PLAN",
        "TARRAGON-TRANSFER-CODE",
        "TARRAGON-SPACE-PLAN",
        "TARRAGON-PLACE-PLAN",
        "TARRAGON-CORE",
        "TARRAGON-PLACE-CODE",
        "ANISE-PATH-CODE",
        "FENNEL-CORE",
        "SORREL-ORDER-CODE",
        "GINGER-INPUTS",
        "GINGER-LOCATIONS",
        "GINGER-DECIDE-CODE",
        "GINGER-READ-CODE",
        prefix + "-READS",
        prefix + "-SCORES",
        prefix + "-PATHS",
    )
    if action == "verify":
        check_seals(base.replace("_", "-").upper())
    d = frozen(mode)
    views = np.empty((N, len(NAMES), 3, 3, 2), "i")
    stats = np.empty((N, len(CASETAGS), len(FIELDS)), "d")
    t = clock()
    for j, ((s, e), page) in enumerate(zip(requests(mode), observations(mode), strict=True)):
        check(e.j == j and e.w == s.ids["tokens"] == page.w)
        space = Space.make(e, page)
        views[j], stats[j] = place(e, space, d["raw"][j], d["issued"][j])
        if (j + 1) % 100 == 0:
            print(mode, j + 1, round(clock() - t, 3), flush=True)
    check(j + 1 == N and np.isfinite(stats).all() and (stats >= 0).all())
    f = path(mode)
    h = save(f, dict(names=np.asarray(NAMES), views=views))
    row = dict(
        mode=mode,
        n=N,
        views=len(NAMES),
        calls=int(stats[:, :, FIELDS.index("calls")].sum()),
        bytes=f.stat().st_size,
        sha=h,
        stats=hashlib.sha256(stats).hexdigest(),
    )
    if action == "export":
        write(base, [row])
    check(public(base) == [{k: str(v) for k, v in row.items()}])
    published(mode)
    print("verified", mode, action, h)


if __name__ == "__main__":
    run(*sys.argv[1:])
