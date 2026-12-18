"""Replay the two unlabelled archival schedules with an independent, complete heap."""

import sys

import numpy as np

from src import cherry, lychee
from src.data import RESULTS
from src.guava import Bursts
from src.guten import check
from src.mango_stats import DRAWS, SEED
from src.papaya_order import SEED as ORDER
from src.pecan import BILLS, Draws, simulate, verify
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .ash_read import population
from .cherry_fit import reopen
from .common import write


def copies(stage):
    d, q = population(stage)
    _, cluster = np.unique(d.cluster[q], return_inverse=True)
    check(len(q) == 2048 and cluster.max() == 47)
    w = np.random.default_rng(SEED).multinomial(48, np.full(48, 1 / 48), DRAWS + 1)
    w[0] = 1
    n = w @ np.bincount(cluster)
    check((n > 0).all() and n[0] == 2048)
    return cluster, w, n


def measure(stage, allowance, shuffle, draws, offers, depth):
    n = len(offers)
    tab = Bursts.make(offers, depth)
    original = tab.tally(n, allowance)
    check(original.sum() == allowance)
    goal, sizes = simulate(draws, offers, original)
    oracle, minimum = simulate(draws, offers, original, "exact")
    check(np.array_equal(oracle, goal) and len(minimum) == int((goal - original).max()))
    reached, cost = verify(draws, offers, goal)
    check(np.array_equal(reached, goal) and np.array_equal(cost, draws.budget))
    # A second check reconstructs sums of depth indicators and query-step signatures.
    rng = np.random.default_rng(51578)
    v = rng.integers(0, 100000000, (n, 9, 3)).astype("d")
    a, b = tab.apply(draws.cluster, draws.weight, draws.budget, v)
    u, k = Bursts.make(offers, goal).apply(draws.cluster, draws.weight, draws.budget, v)
    check(np.array_equal(a, u) and np.array_equal(b, cost) and np.array_equal(k, b))
    # Count draws which cannot be audited solely from the original paid cells.
    v = (np.arange(9) > original[:, None]).astype("d")[:, :, None]
    absent, _ = tab.apply(draws.cluster, draws.weight, draws.budget, v)
    check(absent[0, 0] == 0)
    detail = dict(
        stage=stage,
        allowance=allowance,
        shuffle=int(shuffle),
        draws=len(cost) - 1,
        served=int(cost.sum()),
        outside=int((absent > 0).sum()),
        maximum=int(absent.max()),
        n=n,
        full=n * 8,
        available=int(depth.sum()),
        purchased=int(original.sum()),
        required=int(goal.sum()),
        extra=int((goal - original).sum()),
        fraction=float(goal.sum() / (n * 8)),
        overhead=float((goal - original).sum() / allowance),
        questions=int((goal != original).sum()),
        rounds=len(sizes),
        first=sizes[0] if sizes else 0,
        last=sizes[-1] if sizes else 0,
        minimum=len(minimum),
        divergences=0,
    )
    steps = [
        dict(stage=stage, allowance=allowance, shuffle=int(shuffle), wave=i + 1, calls=k)
        for i, k in enumerate(sizes)
    ]
    return detail, steps


def run(stage, act):
    check(stage in ("tune", "check") and act in ("export", "verify"))
    uid = stage.upper()
    check_seals(
        "PECAN-PLAN",
        "PECAN-CORE",
        "PECAN-CHECK-CODE",
        "GUAVA-CORE",
        "LYCHEE-CORE",
        "LYCHEE-" + uid + "-BIDS",
        "CHERRY-CORE",
        "CHERRY-" + uid + "-PREDICTED",
        "CHERRY-" + uid + "-GRADED",
    )
    cluster, w, n = copies(stage)
    key = reopen(stage)["bid"][cherry.NAMES.index(cherry.MAIN)]
    later = lychee.reopen(stage)["later"][0]
    perm = np.random.default_rng(ORDER).permutation(len(key))
    rows = []
    waves = []
    for shuffle, start in enumerate((key, key[perm])):
        y, d = lychee.bids(start, later, 1.0, 0.25)
        y = np.where(np.arange(8) < d[:, None], y, 0.0)
        for b in BILLS:
            draws = Draws.make(cluster, w, n * b // 2048)
            row, steps = measure(stage, b, shuffle, draws, y, d)
            print(row, flush=True)
            rows.append(row)
            waves += steps
    name = "pecan_" + stage + "_"
    path = RESULTS / (name + "coverage.npz")
    check(act == "export" or path.exists())
    save(path, dict(n=n, weights=w))
    for label, out in (("cost", rows), ("waves", waves)):
        if act == "export":
            write(name + label, out)
        check(table(name + label) == [{k: str(v) for k, v in x.items()} for x in out])
    print("verified", stage, act, len(rows), sum(r["served"] for r in rows), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
