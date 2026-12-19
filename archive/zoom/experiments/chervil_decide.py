"""Choose answer coordinates and seal every action before grading."""

import sys
from time import perf_counter as clock

import numpy as np

from src.caraway import BASE
from src.chervil_field import EPS_LOG, METHODS, NONE, NULL, PRIMARY, decide
from src.chervil_store import public, requests
from src.guten import check
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write


def path(which):
    return BASE / ("chervil-" + which + "-choices.npz")


def from_file(which):
    f = path(which)
    check(digest(f) == public(which + "_choices")[0]["sha"])
    with np.load(f) as z:
        d = dict(z)
    check(tuple(d["methods"]) == METHODS)
    return d


def thresholds():
    table = public("thresholds")
    z = np.full((len(METHODS), 2), np.nan)
    for r in table:
        z[METHODS.index(r["name"]), ("long", "short").index(r["task"])] = float(r["score"])
    check(np.isfinite(z).all())
    return z


def build(which):
    choice = []
    confidence = []
    diag = []
    start = clock()
    for i, e in enumerate(requests(which)):
        plans, score, v = decide(e)
        check(np.array_equal(plans == NULL, score == NONE))
        check(
            (plans[:, 0] >= -1).all()
            and (plans[:, 0] < len(e.src)).all()
            and (plans[:, 1] >= -3).all()
            and (plans[:, 1] < len(e.unit)).all()
        )
        choice.append(plans)
        confidence.append(score)
        diag.append(v)
        if (i + 1) % 500 == 0:
            print(which, i + 1, round(clock() - start, 3), flush=True)
    full = np.array(choice)
    scores = np.array(confidence)
    d = np.array(diag)
    check(len(full) == (887 if which == "val" else 7830) and d[:, [1, 3]].max() <= EPS_LOG)
    raw = dict(methods=np.array(METHODS), choices=full, scores=scores)
    if which == "eval":
        raw["issued"] = np.where(scores >= thresholds(), full, NULL)
    f = path(which)
    h = save(f, raw)
    return dict(
        part=which,
        n=len(choice),
        primary=PRIMARY,
        policies=len(METHODS),
        max_half_it=int(d[:, 0].max()),
        max_strong_it=int(d[:, 2].max()),
        max_half_err=float(d[:, 1].max()),
        max_strong_err=float(d[:, 3].max()),
        bytes=f.stat().st_size,
        sha=h,
    )


def run(which, action):
    check(which in ("val", "eval") and action in ("export", "verify"))
    check_seals(
        "CHERVIL-DECISIONS-PLAN",
        "CHERVIL-DECIDE-CODE",
        "CHERVIL-STORE-CODE",
        "CHERVIL-" + which.upper() + "-SCORES",
    )
    if which == "eval":
        check_seals("CHERVIL-SELECTED")
    if action == "verify":
        check_seals("CHERVIL-" + which.upper() + "-CHOICES")
    result = build(which)
    if action == "export":
        write("chervil_" + which + "_choices", [result])
    else:
        check({k: str(v) for k, v in result.items()} == public(which + "_choices")[0])
    from_file(which)
    print("verified", which, action, result["n"], result["max_half_err"], result["max_strong_err"])


if __name__ == "__main__":
    run(*sys.argv[1:])
