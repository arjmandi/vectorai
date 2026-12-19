"""Estimate the new movement-actor entropy model using the frozen training set."""

import json
from time import perf_counter as clock

import numpy as np
from memory_fit import fit_model
from reserve_wire import fit, split
from window_basis import frame
from window_data import ROOT
from window_encode import CACHE, load
from window_fit import fields, prior
from window_wire import simplify

from common import digest, save_json, verify

FILE = CACHE / "reserve.npz"
INFO = ROOT / "reserve-train.json"


def weights():
    meta = json.loads(INFO.read_text())
    with np.load(verify(FILE, meta["sha256"])) as q:
        return dict(q)


def train():
    h = frame()
    y, meta = load("train")
    off = meta["offsets"]
    start = clock()
    f = fields(y, h)
    coarse = simplify(split(f, off))[off[1] : off[2]]
    cells = np.unique(coarse, axis=0)
    coef = fit_model(coarse, cells)
    unseen = y[off[1] : off[2]][coarse[:, 0] == 0].mean(0, dtype=float).astype("f4")
    np.savez(FILE, cells5=cells.astype("i1"), coef5=coef, unseen=unseen)
    stats = dict(
        seconds=clock() - start,
        bytes=FILE.stat().st_size,
        sha256=digest(FILE),
        movements=int((coarse[:, 0] == 0).sum()),
    )
    p = prior()
    p.update(cells5=cells, coef5=coef, unseen=unseen)
    for v in ("original", "edited"):
        y, a = load("dev", v)
        f = fields(y, h)
        _, info = fit(f, a["offsets"], p, 2048)
        stats[v] = info
    save_json(INFO, stats)
    print(stats)


if __name__ == "__main__":
    train()
