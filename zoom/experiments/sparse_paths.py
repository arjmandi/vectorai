"""Verify the localized path algorithm against two earlier complete computations."""

import sys
from time import perf_counter as clock

import numpy as np

from src.data import RESULTS
from src.guten import check
from src.guten_acquire import scores
from src.guten_inspect import divide, mass
from src.sparse_paths import Path, run
from src.velocity_store import check_seals

from .common import write
from .defer_views import FILE
from .guten_data import catalog
from .guten_forecast import load
from .reader_replay import records
from .veto_views import arrays


def paths(left, right, n, s, t):
    order = np.argsort(-s, axis=1, kind="stable")
    caps = mass(np.stack((s, np.minimum(t, s + 2)), axis=2))
    check(s.shape == t.shape == left.shape == right.shape and np.isfinite(t).all())
    streams = [Path(a, b, n, x, y) for a, b, x, y in zip(left, right, order, caps, strict=True)]
    return streams


def one(meta, ref, original, seen, b):
    z, info = load(meta)
    check(info["book"]["sha"] == ref["sha"] and meta["book"] == ref["book"])
    s, t = (scores(z, k) for k in ("initial", "read"))
    n = int(meta["words"])
    check(np.array_equal(s, original["initial"][b]) and np.array_equal(t, original["reply"][b]))

    def ask(q, j, h, m):
        for i, col, k, budget in zip(q, j, h, m, strict=True):
            tag = "shape_" + ("reply" if k else "syntax") + "_"
            yield divide(z[tag + "extent"][i, col], z[tag + "mass"][i, col], budget)

    start = clock()
    curves = paths(z["left"], z["right"], n, s, t)
    x, gain, stats = run(curves, ask)
    elapsed = clock() - start
    # The earlier output is independently verified against eager integration
    # of all 32 distributions after each fixed prefix.
    for k, data in (("starts", x), ("gain", gain)):
        check(np.array_equal(original[k][b, 3:].transpose(1, 0, 2), data))
    occurrences = original["span"][b, 3:] > 0
    active = original["turn"][b, 3:] > 0
    same = np.stack([((active == j) & occurrences).any(0) for j in (0, 1)], axis=-1)
    paid = sum(int(np.sum(r)) for r in active)
    check(paid == 30 * sum(range(33)) and (same.sum(2) <= 2).all() and (seen == 30))
    return dict(
        book=meta["book"],
        requests=seen,
        choices=len(x) * x.shape[1],
        **stats,
        eager=occurrences.size,
        independent=int(occurrences.sum()),
        union=int(same.sum()),
        available=same.size,
        seconds=elapsed,
    )


def run_all(verify):
    check_seals(
        "SPARSE-PATHS-CODE",
        "GUTEN-TEST-FORECASTS",
        "DEFER-VIEWS",
        "DEFER-VIEWS-CODE",
        "DEFER-CORE",
        "GUTEN-WINDOWS",
        "GUTEN-INSPECT",
    )
    key = "sparse_paths"
    if verify:
        check_seals("SPARSE-PATHS")
    else:
        check(not (RESULTS / (key + ".csv")).exists())
    source = arrays(FILE)
    logs = []
    for b, (m, ref) in enumerate(
        zip(catalog("test"), records("guten_test_forecasts"), strict=True)
    ):
        logs.append(one(m, ref, source, int(m["questions"]), b))
    check(len(logs) == 60)
    if not verify:
        write(key, logs)
    for a, b in zip(logs, records(key), strict=True):
        check(all(str(v) == b[s] for s, v in a.items() if s != "seconds"))
    print("verified", {key: sum(t[key] for t in logs) for key in logs[0] if key != "book"})


if __name__ == "__main__":
    check(sys.argv[1:] in (["run"], ["verify"]))
    run_all(sys.argv[1] == "verify")
