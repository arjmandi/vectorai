"""Measure repairs of ordered events without changing any questions or predictions."""

import sys

import numpy as np

from src import borage
from src.caraway import normalized
from src.chervil_labels import tags
from src.chervil_store import requests
from src.data import RESULTS
from src.guten import check
from src.sorrel_order_stats import build, report
from src.tulip import save
from src.velocity_store import check_seals

from .common import write
from .fennel_choose import public


def inputs(mode, part):
    stream = requests(part) if mode == "original" else borage.requests(part)
    for e, (shard, num, title, seen, t) in zip(stream, tags(part), strict=True):
        check((e.shard, e.j, normalized(e.title)) == (shard, num, title))
        yield e, title, seen, t


def run(mode, part, action):
    check(
        mode in ("original", "trained")
        and part in ("val", "eval")
        and action in ("export", "replay", "verify")
    )
    base = "sorrel_" + mode + "_" + part + "_order"
    check_seals(
        "SORREL-PLAN",
        "SORREL-ORDER-PLAN",
        "SORREL-ORDER-CODE",
        "CHERVIL-CORE",
        "CHERVIL-STORE-CODE",
        "CHERVIL-GRADE-CODE",
        ("CHERVIL" if mode == "original" else "BORAGE") + "-" + part.upper() + "-SCORES",
    )
    if mode == "trained":
        check_seals("BORAGE-SCORE-CODE")
    if action != "export":
        check_seals(base.replace("_", "-").upper())
    f = RESULTS / (base + ".npz")
    if action != "replay":
        known = build(inputs(mode, part), part)
        if action == "export":
            save(f, known)
    with np.load(f) as z:
        d = dict(z)
    if action != "replay":
        check(set(d) == set(known) and all(np.array_equal(known[k], x) for k, x in d.items()))
    rows = []
    pairs = []
    for k in ("val",) if part == "val" else ("eval", "familiar", "other"):
        r, p = report(mode, k, d)
        rows += r
        pairs += p
    for suffix, data in (("summary", rows), ("paired", pairs)):
        name = base + "_" + suffix
        if action == "export":
            write(name, data)
        check(public(name) == [{k: str(x) for k, x in r.items()} for r in data])
    print("verified", mode, part, action, len(rows), len(pairs), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
