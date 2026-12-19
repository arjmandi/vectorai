"""Independent accuracy checks for the exact price and its cheaper enclosures."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.brush import PROBE, artificial
from src.conserve import ScalarGrid
from src.flip_price import crossing
from src.harmonic import Curves, Prices, Sweep
from src.harmonic_bound import Limited

from .common import write
from .conserve_data import NEW, load, read, truth
from .forum_index import TEST
from .harmonic_select import CARD, single

EXTRA = ("random", "rare", "singular", "neutral")
STEPS = (1, 2, 4, 5, 6, 8, 12, 16)


def independent(task, n):
    seed = 143503 + EXTRA.index(task)
    rng = np.random.default_rng(seed)
    a, b = rng.dirichlet(np.ones(16), size=2)
    if task == "rare":
        a[0] = 1e-14
        a /= a.sum()
        b[0] = 0.2
        b /= b.sum()
    elif task == "singular":
        a[0] = 0
        b[1] = 0
        a /= a.sum()
        b /= b.sum()
    elif task == "neutral":
        b = (1 - 1e-9) * a + 1e-9 * b
    p = artificial(n, False, seed)
    return a, b, truth(p, a, b)


def accuracy(task, data, a, b, selection):
    p = data["p"]
    expected = data["y"]
    old = crossing(p, a, b)
    exact = Prices(32, a, b)(p)
    field = Curves(32, a, b)(p)
    slope, gain = field.read(PROBE)
    evaluated = Sweep(32, a, b, PROBE)(p)
    initial, end = field.read([0, 1])
    scalar = ScalarGrid(32, a, b, PROBE).solve(p)[2]

    def distance(x, y):
        return float(np.max(np.abs(x - y)))

    vals = dict(
        price=distance(exact, expected),
        price_crossing=distance(exact, old),
        single=distance(evaluated, data["probe"]),
        interpolated=distance(slope, data["probe"]),
        start=distance(initial[:, 0], data["g"][:, 0]),
        end=distance(initial[:, -1], data["g"][:, -1]),
        integral=distance(end[:, -1], expected),
        total=distance(gain.sum(2), data["other"] - data["v"][:, [0]]),
        scalar=distance(scalar, data["other"]),
    )
    tag = dict(task=task, n=len(p), panel="forums" if task in TEST else task)
    tests = []
    for mode, c in selection.items():
        if mode == "all":
            continue
        for r in sorted(set([c["start"], c["middle"]]) - {0}):
            scheme = Limited(32, a, b, r, mode=mode)
            centre, spread = scheme.estimate(p)
            error = abs(expected - centre)
            shortage = error - spread
            tests.append(
                dict(
                    **tag,
                    mode=mode,
                    nodes=r,
                    worst=shortage.max(),
                    misses=(shortage > 0).sum(),
                    max_error=error.max(),
                    avg_error=error.mean(),
                    mean_bound=spread.mean(),
                    max_bound=spread.max(),
                    ratio=np.max(error / spread),
                )
            )
    depth = []
    for r in STEPS:
        result = Prices(32, a, b, r)(p)
        err = np.abs(result - expected)
        depth.append(
            dict(
                **tag,
                nodes=r,
                mae=err.mean(),
                rmse=np.sqrt(np.mean(err**2)),
                max_abs=err.max(),
                eff_max=np.max(abs(result.sum(1) - expected.sum(1))),
            )
        )
    return dict(**tag, **vals, largest=max(vals.values())), tests, depth


def run(pilot):
    single()
    choices = json.loads(CARD.read_text())
    rows, box, grid = [], [], []
    for task in ("android",) if pilot else (*TEST, *NEW, *EXTRA):
        start = clock()
        if task in EXTRA:
            a, b, d = independent(task, 256)
        else:
            a, b = load()
            d = truth(read(task, 64)["p"], a, b) if pilot else read(task)
        check, trials, rates = accuracy(task, d, a, b, choices)
        check["audit_s"] = clock() - start
        rows.append(check)
        grid.extend(rates)
        box.extend(trials)
        print(task, check["largest"], max(x["worst"] for x in trials), check["audit_s"], flush=True)
    if not pilot:
        write("harmonic_accuracy", rows)
        write("harmonic_box", box)
        write("harmonic_grid", grid)
    if max(x["largest"] for x in rows) > 1e-10 or sum(x["misses"] for x in box):
        raise ArithmeticError("Unresolved numerical accuracy failure")


if __name__ == "__main__":
    run({"test": False, "pilot": True}[sys.argv[1]])
