"""Separate changes to the original ridge objective from changes in arithmetic."""

import sys

import numpy as np
import torch

from src.tokenflow import index, table, unpack

from .attribution import check, get, record, report, verify_plan
from .attribution_probe import READS, training_codes
from .attribution_words import decode
from .common import BOOKS, OUT


def normal(x, y, dtype):
    cols = x.shape[1] + 1
    if dtype == "f":
        a = np.column_stack([x, np.ones(len(x), dtype="f")])
        g, b = a.T @ a, a.T @ y
    else:
        # Accumulate in double precision using identical rows and a bounded temporary.
        g = np.zeros((cols, cols), dtype="d")
        b = np.zeros((cols, y.shape[1]), dtype="d")
        for start in range(0, len(x), 1024):
            chunk = x[start : start + 1024]
            a = np.column_stack([chunk, np.ones(len(chunk), dtype="d")])
            g += a.T @ a
            b += a.T @ y[start : start + 1024].astype("d")
    penalty = 1e-4 * np.trace(g) / len(g) + 0.001
    g.flat[:: len(g) + 1] += penalty
    return g, b, float(penalty)


def probes(mode):
    base = get("training_controls")
    addr, ids = training_codes()
    y = np.load(OUT / "dictionary.npy")[ids]
    stats, matrices = [], {}
    for name, method in READS.items():
        x = table(3, 33, method)[addr]
        hi, rhs, lam = normal(x, y, "d")
        for key, (a, b, delta) in (("saved", normal(x, y, "f")), ("stable", (hi, rhs, lam))):
            w = np.linalg.solve(a, b).astype("f")
            if key == "saved":
                check(np.array_equal(w, base[name]), name)
            eigen = np.linalg.eigvalsh(a.astype("d"))
            test_res = np.linalg.norm(hi @ w.astype("d") - rhs) / np.linalg.norm(rhs)
            obj = 0.0
            for i in range(0, len(x), 1024):
                z = x[i : i + 1024].astype("d")
                err = z @ w[:-1] + w[-1] - y[i : i + 1024]
                obj += np.sum(err**2)
            obj += lam * np.sum(w.astype("d") ** 2)
            stats.append(
                dict(
                    train=name,
                    fit=key,
                    n=len(x),
                    constant=int(np.sum(np.ptp(x, axis=0) == 0)),
                    penalty=f"{delta:.10f}",
                    min_eigen=f"{eigen[0]:.10f}",
                    max_eigen=f"{eigen[-1]:.6f}",
                    residual=f"{test_res:.12f}",
                    loss_per_position=f"{obj / len(y):.12f}",
                    slope_norm=f"{np.linalg.norm(w[:-1]):.8f}",
                    intercept_norm=f"{np.linalg.norm(w[-1]):.8f}",
                )
            )
            matrices[f"{name}_{key}"] = w
        del x
    record("precision_model", matrices, mode)
    report("conditioning", stats, mode)
    return matrices


def run(mode):
    verify_plan()
    torch.set_num_threads(1)
    weights = probes(mode)
    vocab = np.load(OUT / "dictionary.npy")
    for book in BOOKS:
        with np.load(OUT / f"{book}-latent.npz") as f:
            address = index(unpack(f["packed"], 3, 384), 3)
        output = {}
        for tag, w in weights.items():
            for case in ("direct", "zero"):
                matrix = w.copy()
                if case == "zero":
                    matrix[-1] = 0
                output[f"{tag}_{case}"] = decode(address, table(3, 33, "identity"), matrix, vocab)
                print(book, tag, case, flush=True)
        record("precision_" + book, output, mode)


if __name__ == "__main__":
    run(sys.argv[1])
