"""Seal all answer indices and nested paths before any English reference grading."""

import sys
from collections import defaultdict
from time import perf_counter as clock

import numpy as np

from src import borage
from src.chervil import assemble
from src.chervil_field import METHODS
from src.chervil_store import SourceRows, capture, models
from src.ginger import N, public
from src.ginger_choose import LABELS, act, frozen, path, requests, stored
from src.ginger_read import MODES, observations
from src.guten import check
from src.tulip import save
from src.velocity_store import check_seals

from .chervil_decide import thresholds
from .common import write


def measure(mode):
    table = models() if mode == "original" else borage.load_models()
    block = [(SourceRows.from_page(p), assemble(p)) for p in observations(mode)]
    check(len(block) == N)
    d = capture(table, block)
    check(len(d["pc"]) == 14851 and np.array_equal(d["rows"], np.arange(N)))
    if mode == "trained":
        other = stored("original", "scores")
        for key in ("rows", "sources", "parents", "locations"):
            check(np.array_equal(d[key], other[key]))
    f = path(mode, "scores")
    h = save(f, d)
    return dict(
        mode=mode,
        n=N,
        passages=len(d["pc"]),
        guesses=len(d["ps"]),
        primary=int(d["primary"].sum()),
        bytes=f.stat().st_size,
        sha=h,
    )


def predict(mode):
    cuts = thresholds() if mode == "original" else borage.thresholds()
    buf = defaultdict(list)
    t = clock()
    for i, (src, entry) in enumerate(requests(mode)):
        check(entry.j == i and len(entry.w) == src.n)
        for k, v in act(entry, cuts).items():
            buf[k].append(v)
        if (i + 1) % 100 == 0:
            print(mode, i + 1, round(clock() - t, 3), flush=True)
    data = {k: np.asarray(v) for k, v in buf.items()}
    check(len(data["issued"]) == N)
    data.update(cuts=cuts, methods=np.array(METHODS), screens=np.array(LABELS))
    f = path(mode, "paths")
    h = save(f, data)
    return dict(
        mode=mode,
        n=N,
        methods=len(METHODS),
        screens=len(LABELS),
        error=float(data["diag"][:, [1, 3]].max()),
        calls=int(data["indices"][:, :, 1].sum()),
        bytes=f.stat().st_size,
        sha=h,
    )


def run(mode, phase, action):
    check(mode in MODES and phase in ("scores", "paths") and action in ("export", "verify"))
    base = "GINGER-" + mode.upper()
    check_seals(
        "GINGER-PLAN",
        "GINGER-DECIDE-PLAN",
        "GINGER-ASSOCIATION-PLAN",
        "GINGER-SOURCE-PLAN",
        "GINGER-INPUT-CODE",
        "GINGER-INPUTS",
        "GINGER-LOCATIONS",
        "GINGER-READ-CODE",
        base + "-READS",
        "GINGER-DECIDE-CODE",
        "CHERVIL-CORE",
        "CHERVIL-STORE-CODE",
        "CHERVIL-DECIDE-CODE",
        "CHERVIL-FITTED",
        "CHERVIL-SELECTED",
        "FENNEL-CORE",
        "ANISE-PATH-CODE",
        "ANISE-SELECTED",
    )
    if phase == "paths":
        check_seals(base + "-SCORES")
    if mode == "trained":
        check_seals("BORAGE-FITTED", "BORAGE-SCORE-CODE", "GINGER-ORIGINAL-SCORES")
        if phase == "paths":
            check_seals("BORAGE-VAL-QA")
    if action == "verify":
        check_seals(base + "-" + phase.upper())
    row = measure(mode) if phase == "scores" else predict(mode)
    key = mode + "_" + phase
    if action == "export":
        write("ginger_" + key, [row])
    check(public(key) == [{k: str(v) for k, v in row.items()}])
    if phase == "paths":
        frozen(mode)
    else:
        stored(mode, phase)
    print("verified", mode, phase, action, row)


if __name__ == "__main__":
    run(*sys.argv[1:])
