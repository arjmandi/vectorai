"""Commit every address independently of correctness before evaluating any of them."""

import sys
from time import perf_counter as clock

import numpy as np

from src.guten import check
from src.poppy_decision import book, labels, route, scores
from src.poppy_learn import forecast
from src.poppy_store import address, graph, inventory, read
from src.poppy_value import FOLDS
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write


def frozen(r, info, names):
    f = address(r["book"], "choice")
    check(
        info["features"] == r["sha"]
        and info["book"] == r["book"]
        and info["split"] == r["split"]
        and digest(f) == info["sha"]
    )
    with np.load(f) as z:
        check(z["names"].tolist() == names and z["selected"].shape == (30, len(names), 3))
        return z["selected"]


def run(split, action):
    check(action in ("export", "verify"))
    check_seals(
        "POPPY-FITTED",
        "POPPY-FIT-PLAN",
        "POPPY-DECISION-CODE",
        "POPPY-SELECT-CODE",
        "POPPY-VALUE-CODE",
        "POPPY-LEARN-CODE",
    )
    if split == "test":
        check_seals("POPPY-SELECTED", "POPPY-TEST-PREDICTIONS", "POPPY-PREDICT-CODE")
    stamp = clock()
    out = []
    base = None
    for j, (r, p) in enumerate(zip(inventory(split), read(split + "_predictions"), strict=True)):
        start = clock()
        check(int(p["fold"]) == (j % FOLDS if split == "val" else -1))
        layout, old, fields, x = graph(r)
        y = forecast(r, p)
        choices = book(old)
        names = labels(choices)
        check(len(names) == len(set(names)))
        if base is None:
            base = names
        check(base == names)
        t = clock()
        utility = scores(y, fields, x)
        assign = route(layout, utility)
        end = clock()
        if action == "export":
            f = address(r["book"], "choice")
            sha = save(f, dict(names=np.asarray(names), selected=assign))
            info = dict(
                book=r["book"],
                split=split,
                features=r["sha"],
                predictions=p["sha"],
                methods=len(choices),
                nodes=len(x),
                setup=t - start,
                paths=end - t,
                bytes=f.stat().st_size,
                sha=sha,
            )
        else:
            info = read(split + "_placements")[j]
        check(info["predictions"] == p["sha"] and np.array_equal(frozen(r, info, names), assign))
        out.append(info)
        if j % 5 == 0:
            print(split, action, j + 1, len(x), round(clock() - stamp, 2), flush=True)
    if action == "export":
        write("poppy_" + split + "_placements", out)
    print("verified", split, action, len(out), len(base))


if __name__ == "__main__":
    run(*sys.argv[1:])
