"""Fit independent public PCA and k-means controls."""

import json
import resource
from time import perf_counter as clock

import numpy as np
from sklearn.cluster import KMeans
from window_basis import frame
from window_data import ROOT
from window_encode import CACHE, load
from window_head import project
from window_static import MAX_B, MODES, encode, solve

from common import digest, save_json, verify

SPEC = ROOT / "window-static.json"
BANK = CACHE / "static.npz"


def load_bank():
    spec = json.loads(SPEC.read_text())
    with np.load(verify(BANK, spec["sha256"])) as q:
        return dict(q)


def main():
    y, _ = load("train")
    h = frame()
    start = clock()
    a = y - h["center"]
    u = np.linalg.eigh(a.T @ a)[1][:, ::-1][:, :MAX_B].copy()
    z = a @ u
    means = np.array([[v[v <= 0].mean(), v[v > 0].mean()] for v in z.T])
    params = dict(pca=u, means=means)
    out = {}
    x = project(y, h)
    for b in range(1, MAX_B + 1):
        ids = KMeans(n_clusters=1 << b, random_state=88124, n_init=3, max_iter=75).fit_predict(x)
        params[f"c{b}"] = np.array(
            [y[ids == i].mean(0, dtype=float) for i in range(1 << b)], dtype="f4"
        )
    np.savez(BANK, **params)
    out.update(
        train_s=clock() - start,
        bytes=BANK.stat().st_size,
        sha256=digest(BANK),
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    y, _ = load("dev")
    for mode in MODES:
        wire, meta = encode(y, h, params, mode, 2048)
        err = float(100 * np.linalg.norm(y - solve(wire, h, params)) / np.linalg.norm(y))
        out[mode] = dict(rrse=err, **meta)
        print(mode, err, meta, flush=True)
    save_json(SPEC, out)


if __name__ == "__main__":
    main()
