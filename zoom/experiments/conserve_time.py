"""Separate full calls, ablations and repeat reads. All runtimes are CPU wall time."""

import os
import sys
from time import perf_counter as clock

import numpy as np
import pandas as pd

from src.brush import PROBE
from src.conserve import ScalarGrid, positions, refine
from src.flip_price import crossing

from .common import write
from .conserve_data import load, read, readers
from .conserve_eval import interval
from .conserve_path import CUTS, direct
from .forum_index import TEST


def jobs(p, a, b, nets):
    network, rival, rate = nets
    source = network.draw(p)
    one = ScalarGrid(32, a, b)
    grid = {n: ScalarGrid(32, a, b, positions(n)) for n in CUTS}
    full = one.constraints(p)
    corrected = full.complete(source)
    raw = source.integral()
    return {
        "crossing": lambda: crossing(p, a, b),
        "field": lambda: network.draw(p).integral(),
        "integral": lambda: rival.draw(p).integral(),
        "prior": lambda: rate * p[:, :-1],
        "field_full": lambda: one.constraints(p).solve(network.draw(p).integral()),
        "integral_full": lambda: one.constraints(p).solve(rival.draw(p).integral()),
        "prior_full": lambda: one.constraints(p).solve(rate * p[:, :-1]),
        "with_setup": lambda: ScalarGrid(32, a, b).constraints(p).solve(network.draw(p).integral()),
        "write": lambda: one.constraints(p).complete(network.draw(p)).rates,
        "write_flat": lambda: one.constraints(p).complete(network.draw(p), constant=True).rates,
        "read13": lambda: direct(corrected, PROBE),
        "constraints": lambda: one.constraints(p).initial,
        "project": lambda: full.solve(raw),
        "draw": lambda: network.draw(p).rates,
        "prepare": lambda: ScalarGrid(32, a, b).tv,
        "load_models": lambda: readers()[-1],
        **{
            f"refine_{n}": (lambda g=g: refine(network.draw(p), *g.partition(p)).legal)
            for n, g in grid.items()
        },
    }


def timings(task, p, labels, nets, a, b, repeat, rng):
    functions = jobs(p, a, b, nets)
    # First call initializes native code and warms all methods. No test observations are cached.
    for f in functions.values():
        f()
    out = []
    for rep in range(repeat):
        for j, k in enumerate(rng.permutation(list(functions))):
            f = functions[k]
            start = clock()
            result = f()
            elapsed = clock() - start
            err = 0.0
            if k == "crossing":
                err = float(np.max(np.abs(labels - result)))
                if err > 1e-10:
                    raise ArithmeticError("Exact baseline differs from quadrature")
            checksum = (
                sum(np.sum(x) for x in result) if isinstance(result, tuple) else np.sum(result)
            )
            if not np.isfinite(checksum):
                raise ArithmeticError("Nonfinite call")
            del result
            out.append(
                dict(
                    task=task,
                    n=len(p),
                    method=k,
                    rep=rep,
                    place=j,
                    seconds=elapsed,
                    checksum=checksum,
                    error=err,
                )
            )
    return out


def summarize(rows):
    frame = pd.DataFrame(rows)
    df = frame.pivot_table(index="task", columns="method", values="seconds", aggfunc="median")
    n = frame.groupby("task").n.first().sum()
    idx = np.random.default_rng(88214).integers(len(df), size=(5000, len(df)))
    totals = []
    for col in df.columns:
        t = df[col].to_numpy()
        ref = df.crossing.to_numpy()
        sample = ref[idx].sum(1) / t[idx].sum(1)
        totals.append(
            dict(
                method=col,
                n=n,
                seconds=t.sum(),
                us_per_batch=t.mean() * 1e6,
                us_per_query=t.sum() / n * 1e6,
                **interval(ref.sum() / t.sum(), sample),
            )
        )
    return totals


def run(pilot):
    for key in (
        "VECLIB_MAXIMUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        if os.getenv(key) != "1":
            raise ValueError(f"Run with {key}=1")
    rng = np.random.default_rng(88212)
    a, b = load()
    models = readers()
    rows = []
    for task in ("android",) if pilot else TEST:
        d = read(task, 24 if pilot else None)
        out = timings(task, d["p"], d["y"], models, a, b, 1 if pilot else 5, rng)
        print(task, len(d["y"]), sum(r["seconds"] for r in out), flush=True)
        rows.extend(out)
    stats = summarize(rows)
    if pilot:
        print(next(r for r in stats if r["method"] == "field_full"))
        return
    write("conserve_times", rows)
    write("conserve_clock", stats)


if __name__ == "__main__":
    run({"test": False, "pilot": True}[sys.argv[1]])
