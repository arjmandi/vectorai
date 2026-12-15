"""Audit total and per-site errors across dyadic resolutions at fixed neural output."""

import sys
from time import perf_counter as clock

import numpy as np

from src.brush import PROBE
from src.conserve import ScalarGrid, positions, refine
from src.conserve_curve import Teacher, energy, grid

from .common import write
from .conserve_data import NEW, load, read, readers, truth
from .conserve_eval import summarize
from .forum_index import TEST

CUTS = (1, 2, 4, 8, 16, 32)
MODES = ("raw", "bounded", "signed", "mean", "legal")


def direct(obj, t):
    return obj.gradient(t), obj.trajectory(t)


def inspect(task, d, network, a, b):
    p = d["p"]
    m = p.shape[-1] - 1
    panel = "forums" if task in TEST else task
    pred = network.draw(p)
    bounded = ScalarGrid(m, a, b).constraints(p).complete(pred)
    start = clock()
    model = Teacher.from_law(p, a, b)
    t = clock() - start
    g, z = model.read(PROBE)

    def discrepancy(x, y):
        return float(np.max(np.abs(x - y)))

    ref = dict(
        slopes=discrepancy(g, d["probe"]),
        utility=discrepancy(z.sum(2), d["other"] - d["v"][:, [0]]),
        integral=discrepancy(model.read([1])[1][:, 0], d["y"]),
        opening=discrepancy(model.read([0])[0][:, 0], d["g"][:, 0]),
    )
    if max(ref.values()) > 1e-10:
        raise ArithmeticError("Inconsistent independent references")
    diagnostics = dict(task=task, n=len(p), seconds=t, **ref)
    rows = []
    previous = None
    original = None
    for cut in CUTS:
        endpoints = positions(cut)
        path, cap = ScalarGrid(m, a, b, endpoints).partition(p)
        obj = refine(pred, path, cap)
        x, w = grid(cut, m - 1)
        exact, _ = model.read(x)
        unmodified = energy(pred.gradient(x), exact, w)
        if original is not None:
            np.testing.assert_allclose(unmodified, original, rtol=0, atol=1e-10)
        original = unmodified
        desired = (obj.change**2).sum(1) * m / cut
        samples = np.r_[PROBE, endpoints]
        delta = {}
        for mode in MODES:
            approx = pred if mode == "raw" else bounded if mode == "bounded" else None
            if approx is not None:
                est, gain = direct(approx, samples)
                slope = approx.gradient(x)
            else:
                est, gain = obj.read(samples, mode)
                slope = obj.read(x, mode)[0]
            current = energy(slope, exact, w)
            delta[mode] = current
            bad = slope < -1e-12
            high = slope > cap[:, None, :] + 1e-12
            last = gain[:, -1]
            close = last - d["y"]
            mismatch = discrepancy(gain[:, len(PROBE) :].sum(2), path)
            probe = gain[:, : len(PROBE)] - z
            field = est[:, : len(PROBE)] - g
            residue = probe.sum(2)
            offset = discrepancy(unmodified - current, desired) if mode == "signed" else 0.0
            limit = (current - previous).max() if mode == "signed" and previous is not None else 0.0
            improvement = (current - delta["mean"]).max() if mode == "legal" else 0.0
            if mode in ("legal", "signed") and max(mismatch, offset, limit, improvement) > 1e-10:
                raise ArithmeticError("Projection identity failed")
            if mode in ("bounded", "legal") and (bad.any() or high.any()):
                raise ArithmeticError("Outside modeled range")
            rows.append(
                dict(
                    panel=panel,
                    task=task,
                    n=len(p),
                    cells=cut,
                    method=mode,
                    rmse=np.sqrt(current.mean() / m),
                    decrease=np.mean(unmodified - current) / m,
                    additional=np.mean(previous - current) / m
                    if previous is not None and mode == "signed"
                    else 0.0,
                    probe_rmse=np.sqrt(np.mean(field**2)),
                    probe_max=np.max(abs(field)),
                    value_rmse=np.sqrt(np.mean(probe**2)),
                    value_max=np.max(abs(probe)),
                    total_rmse=np.sqrt(np.mean(residue**2)),
                    total_max=np.max(abs(residue)),
                    price_rmse=np.sqrt(np.mean(close**2)),
                    price_max=np.max(abs(close)),
                    anchor_max=mismatch,
                    low_rate=bad.mean(),
                    high_rate=high.mean(),
                    negative_mass=np.einsum("ntm,t->n", np.maximum(-slope, 0), w).mean(),
                    violated=np.any(high | bad, axis=(1, 2)).mean(),
                    worse=(current - unmodified > 1e-12).mean(),
                    offset_max=offset,
                    nonmonotone_max=limit,
                    legal_increase_max=improvement,
                )
            )
        previous = delta["signed"]
    return diagnostics, rows


def run(pilot):
    network = readers()[0]
    a, b = load()
    checks, scores = [], []
    for task in ("android",) if pilot else (*TEST, *NEW):
        data = truth(read(task, 8)["p"], a, b) if pilot else read(task, 32)
        ref, points = inspect(task, data, network, a, b)
        print(ref, flush=True)
        checks.append(ref)
        scores.extend(points)
    summary = summarize(scores, ["panel", "cells", "method"])
    if pilot:
        print(summary[-1])
        return
    write("conserve_teacher", checks)
    write("conserve_cells", scores)
    write("conserve_path", summary)


if __name__ == "__main__":
    run({"test": False, "pilot": True}[sys.argv[1]])
