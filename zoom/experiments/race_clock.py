"""Conditional cost of normalized survival and every log-rate derivative."""

import argparse
import time

import numpy as np

from src.fragment_rank import marks
from src.patience import field
from src.race_jet import moments
from src.reading_budget import log_wait

from .common import write
from .fragment_design import cache
from .fragment_fit import prediction
from .hop_data import titles
from .volume_data import full, gold

CLOCK = time.perf_counter
BUDGET = 512.0
METHODS = (
    "full",
    "stop",
    "shared",
    "adaptive",
    "mean",
    "fixed2",
    "fixed3",
    "fixed5",
    "fixed7",
    "fixed9",
    "loose1.0",
    "loose0.65",
    "loose0.4",
    "loose0.25",
)
CASES = ("normal", "mild", "spikes", "ties", "rare", "dominant", "skew")
SCALES = (512, 16384, 1048576)


def evaluate(x, w, p, b, tol, method):
    if method in ("full", "stop", "shared"):
        return field(x, w, p, b, tol, method)
    if method.startswith("loose"):
        return field(x, w, p, b, tol, "shared", float(method[5:]))
    if method in ("adaptive", "mean"):
        return moments(x, w, p, b, tol, None if method == "adaptive" else 0)
    return moments(x, w, p, b, tol, int(method[5:]))


def book(j):
    if j not in titles("train"):
        raise ValueError("Training only")
    with np.load(cache(j)) as v:
        ids = v["ids"]
    logits = np.load(prediction("full", j)).astype("d")
    cost = np.array([len(t.split()) for t in full(j)["docs"]], "i")[ids]
    align, hit, need = marks(gold(j), ids)
    groups = []
    for m in range(1, 5):
        loc = (need == m) & (hit.sum(1) == m)
        if not loc.any():
            continue
        order = np.argsort(~hit[loc], axis=1, kind="stable")
        ix = (align[loc, None], order)
        c = cost[ix]
        x = logits[ix] - log_wait(c, 1024.0)
        groups.append((x, c, m))
    return groups, len(align)


def make(n, name, seed=148971):
    if name not in CASES:
        raise ValueError("Invalid generator")
    rng = np.random.default_rng(seed + n + CASES.index(name))
    amount = 1 if n >= 131072 else max(3, 16384 // n)
    p = {"normal": 3, "mild": 1, "spikes": 4, "ties": 2, "rare": 4, "dominant": 3, "skew": 2}[name]
    x = rng.normal(size=(amount, n))
    c = rng.integers(10, 300, x.shape, dtype="i")
    if name == "mild":
        x *= 0.35
    if name == "spikes":
        x[:, p : p + 3] += np.log(n) + 1
    if name == "ties":
        x[:] = 0.0
        c[:] = 190
    if name == "rare":
        x[:, :p] -= 12
    if name == "dominant":
        x[:, :p] += np.log(n) + 3.0
    if name == "skew":
        x *= 3.0
        c = rng.integers(1, 1100, x.shape, dtype="i")
    return [(x, c, p)]


def compare(groups, name, tag, n, tol, repetitions=3, budget=BUDGET, methods=METHODS):
    def call(method, tolerance):
        return [evaluate(x, w, p, budget, tolerance, method) for x, w, p in groups]

    # The reference is independent of all moment/early stopping approximations.
    reference = call("full", 1.0e-12)
    truth = np.concatenate([f.probability for f in reference])
    gradient = np.concatenate([f.gradient for f in reference])
    seconds = {k: [] for k in methods}
    out = {}
    rng = np.random.default_rng(81462 + tag + int(-np.log10(tol) * 100))
    for rep in range(repetitions):
        for method in rng.permutation(methods).tolist():
            begin = CLOCK()
            a = call(method, tol)
            seconds[method].append(CLOCK() - begin)
            if rep == 0:
                value = np.concatenate([f.probability for f in a])
                grad = np.concatenate([f.gradient for f in a])
                valid = np.isfinite(value) & (value > 0) & np.isfinite(grad).all(1)
                prob = np.where(valid, abs(value / truth - 1.0), np.inf)
                err = np.where(valid, abs(grad - gradient).max(1), np.inf)
                passes = valid & (prob <= tol) & (err <= tol)
                guaranteed = method in ("full", "stop", "shared", "adaptive")
                degree = np.concatenate([f.degree for f in a])
                grid = np.concatenate([f.nodes for f in a])
                direct = float((degree >= 0).mean()) if method == "adaptive" else np.nan
                if hasattr(a[0], "shared"):
                    s = np.concatenate([f.shared for f in a])
                    share = s.sum() / grid.sum()
                else:
                    share = np.nan
                out[method] = dict(
                    case=name,
                    tag=tag,
                    width=n,
                    requests=len(value),
                    tol=tol,
                    budget=budget,
                    method=method,
                    controlled=int(guaranteed),
                    valid=int(valid.sum()),
                    passed=int(passes.sum()),
                    failed=int((~passes).sum()),
                    abs_grad=err.max(),
                    relative=prob.max(),
                    mean_grad=err.mean(),
                    mean_relative=prob.mean(),
                    probability_min=truth.min(),
                    degree=degree.mean(),
                    clear=direct,
                    nodes=float(grid.mean()),
                    shared=share,
                )
            del a
    return [
        dict(
            **out[method],
            seconds=np.median(seconds[method]),
            rep=repetitions,
            first=seconds[method][0],
            low=min(seconds[method]),
            high=max(seconds[method]),
        )
        for method in methods
    ]


def run(task):
    for k in METHODS:
        evaluate(np.ones((1, 10)), np.ones((1, 10), "i"), 3, 512.0, 1.0e-5, k)
    values = []
    if task == "shelf":
        for j in titles("train"):
            groups, n = book(j)
            for tol in (1e-3, 1e-6, 1e-9):
                new = compare(groups, "novels", j, 512, tol)
                for row in new:
                    row["eligible"] = n
                values.extend(new)
            write("race_clock_shelf", values)
            print(j, n, new[0]["requests"], new[3]["clear"], new[3]["failed"], flush=True)
    else:
        for i, name in enumerate(CASES):
            for n in SCALES:
                for tol in (1e-3, 1e-6, 1e-9) if name == "normal" else (1e-6,):
                    new = compare(make(n, name), name, i, n, tol, 7 if name == "normal" else 3)
                    values.extend(new)
                    write("race_clock_stress", values)
                    print(
                        name,
                        n,
                        tol,
                        [(f["method"], round(f["seconds"], 4), f["failed"]) for f in new[:5]],
                        flush=True,
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["shelf", "stress"])
    run(p.parse_args().task)
