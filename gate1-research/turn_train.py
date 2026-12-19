"""Shared state quantizers. Calibration uses the disjoint NewsQA pool only."""

import json
import resource
from time import perf_counter as clock

import numpy as np
from qa_direct import choose
from qa_direct_fit import clusters, opq, scalar
from surface_fit import CACHE, MODEL, ROOT, checked, training
from surface_public import context, embeddings, load

from common import digest, save_json, verify

BANK = CACHE / "turn-static.npz"
SPEC = ROOT / "turn-static.json"
RATES = (12, 13, 16)


def examples():
    tok = checked()
    ids = training(tok)
    m = load(MODEL)
    return context(m, embeddings(m)[ids])


def arrays():
    with np.load(verify(BANK, json.loads(SPEC.read_text())["sha256"]), allow_pickle=False) as t:
        return dict(t)


def fit():
    start = clock()
    rng = np.random.default_rng(998017)
    x = examples()
    meta = dict(total=len(x), encoded_s=clock() - start)
    print("prepared", x.shape, meta["encoded_s"], flush=True)
    t = clock()
    p = dict(mu=x.mean(0, dtype="f8").astype("f4"))
    x -= p["mu"]
    p["basis"] = np.linalg.eigh(x.T @ x)[1][:, ::-1].copy()
    scalar(x, p)
    meta["pca_s"] = clock() - t
    print("pca", meta["pca_s"], flush=True)
    feats = x[rng.choice(len(x), 12288, replace=False)]
    t = clock()
    history = {}
    for n in (3, 4):
        history[n] = opq(feats, p, n, rng)
        print("opq", 4 * n, history[n][-1], clock() - t, flush=True)
    meta.update(opq_s=clock() - t, opq=history, opq_train=len(feats))
    # Pay 8 bits for the first stage, then all the remaining bits for a residual.
    t = clock()
    p["coarse"] = clusters(x, 256, 24, rng)
    residual = x - p["coarse"][choose(x, p["coarse"])]
    meta["residual"] = dict(first=float(np.square(residual).mean()))
    for bits in RATES:
        centers = clusters(residual, 1 << (bits - 8), 20, rng)
        p[f"second{bits}"] = centers
        err = residual - centers[choose(residual, centers)]
        meta["residual"][str(bits)] = float(np.square(err).mean())
        print("residual", bits, meta["residual"][str(bits)], clock() - t, flush=True)
    meta.update(rvq_s=clock() - t)
    np.savez(BANK, **p)
    meta.update(
        sha256=digest(BANK),
        elapsed=clock() - start,
        bytes=BANK.stat().st_size,
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_json(SPEC, meta)


if __name__ == "__main__":
    fit()
