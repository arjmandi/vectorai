"""Independent positive-definiteness check and all stable readout crossings."""

import sys

import numpy as np
import torch

from src.tokenflow import index, table, unpack

from .attribution import check, get, record, report, verify_plan
from .attribution_precision import normal
from .attribution_probe import READS, training_codes
from .attribution_words import decode
from .common import BOOKS, OUT


def check_fit(x, y, w):
    lo, _, old = normal(x, y, "f")
    hi, rhs, lam = normal(x, y, "d")
    a = lo.astype("d")
    asymmetry = np.max(abs(a - a.T))
    e, u = np.linalg.eigh((a + a.T) / 2)
    v = u[:, 0]
    q = float(v @ a @ v)
    manual = 0.0
    for i in range(0, len(x), 1024):
        z = x[i : i + 1024].astype("d") @ v[:-1] + v[-1]
        manual += float(z @ z)
    stable = float(v @ hi @ v)
    check(abs(q - e[0]) < 1e-8 and abs(stable - manual - lam) < 1e-7)
    lower = np.linalg.cholesky(hi)
    solution = np.linalg.solve(lower.T, np.linalg.solve(lower, rhs))
    check(np.max(abs(solution - w)) < 3e-7)
    return dict(
        asymmetry=f"{asymmetry:.10f}",
        stored=f"{q:.10f}",
        from_rows=f"{manual + old:.10f}",
        stable=f"{stable:.10f}",
        stable_from_rows=f"{manual + lam:.10f}",
        old_penalty=f"{old:.10f}",
        penalty=f"{lam:.10f}",
        max_discrepancy=f"{np.max(abs(solution - w)):.12f}",
    )


def audit(weights, vocab, mode):
    addr, ids = training_codes()
    y = vocab[ids]
    stats = []
    for name, method in READS.items():
        x = table(3, 33, method)[addr]
        stats.append(dict(train=name, **check_fit(x, y, weights[name + "_stable"])))
        del x
    report("rayleigh", stats, mode)


def run(mode):
    verify_plan()
    torch.set_num_threads(1)
    weights = get("precision_model")
    vocab = np.load(OUT / "dictionary.npy")
    audit(weights, vocab, mode)
    for book in BOOKS:
        with np.load(OUT / f"{book}-latent.npz") as f:
            address = index(unpack(f["packed"], 3, 384), 3)
        output = {}
        for train in READS:
            for test, kind in READS.items():
                for offset in ("bias", "zero"):
                    w = weights[train + "_stable"].copy()
                    if offset == "zero":
                        w[-1] = 0
                    tag = f"{train}_{test}_{offset}"
                    output[tag] = decode(address, table(3, 33, kind), w, vocab)
                    print(book, tag, flush=True)
        record("solver_" + book, output, mode)


if __name__ == "__main__":
    run(sys.argv[1])
