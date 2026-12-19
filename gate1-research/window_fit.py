"""Train public task priors and measure actual event-stream occupancy before choosing a law."""

import json
from time import perf_counter as clock

import numpy as np
from memory_fit import fit_model
from owner_code import binary_width, simplify
from window_basis import frame
from window_data import ROOT, TASKS
from window_encode import CACHE, load
from window_head import infer
from window_wire import (
    ACTORS,
    estimates,
    fit_count,
    positions,
    reduce_events,
    restore_sites,
    sites_by_task,
)

from common import digest, save_json, verify

INFO = ROOT / "window-cost.json"
PRIOR = CACHE / "prior.npz"


def prior():
    spec = json.loads(INFO.read_text())
    with np.load(verify(PRIOR, spec["sha256"])) as q:
        return dict(q)


def fields(y, table):
    f = infer(y, table)[0]
    f[:, 4] = ACTORS[f[:, 4]]
    return f


def train(y, off, h):
    f = fields(y, h)
    model = {}
    for t, x, g in zip(TASKS, sites_by_task(y, off), sites_by_task(f, off), strict=True):
        coarse = simplify(g)
        cells = np.unique(coarse, axis=0)
        model[f"cells{t}"] = cells.astype("i1")
        model[f"coef{t}"] = fit_model(coarse, cells)
        room = g[:, 0] < 2
        facts = np.unique(g, axis=0)
        reduced = np.unique(coarse[room], axis=0)
        a = np.array([x[(g == row).all(1)].mean(0, dtype=float) for row in facts])
        b = np.array([x[(coarse == row).all(1)].mean(0, dtype=float) for row in reduced])
        model[f"facts{t}"] = np.vstack((facts, reduced)).astype("i1")
        model[f"means{t}"] = np.vstack((a, b)).astype("<f4")
    return model


def measure(y, off, h, p):
    f = fields(y, h)
    blobs, patches, sites = reduce_events(f, off, p)
    v = restore_sites(sites)
    assert np.array_equal(v[:, [0, 1, 3, 4]], f[:, [0, 1, 3, 4]])
    keep, other = positions(sites, off)
    n = len(keep) + len(other)
    overhead = 32 + sum(map(len, blobs)) + len(patches)

    def err(z):
        return 100 * float(np.linalg.norm(z - y) / np.linalg.norm(y))

    report = dict(
        overhead=overhead,
        events=list(map(len, blobs)),
        patch=len(patches),
        mandatory=len(keep),
        optional=len(other),
        all_rooms=overhead + binary_width(n),
        required=overhead + binary_width(len(keep)),
        mean_err=err(estimates(v, off, p)),
        all_facts_err=err(estimates(f, off, p)),
    )
    for cap in (1792, 2048):
        if cap < overhead:
            continue
        ordered = np.r_[keep, other]
        selected = ordered[: fit_count(cap - overhead, n)]
        u = v.copy()
        u[selected, 2] = f[selected, 2]
        x = estimates(u, off, p)
        g = fields(x, h)
        wrong = (f != g).any(1)
        report[str(cap)] = dict(
            rooms=len(selected),
            rrse=err(x),
            wrong=[int(v.sum()) for v in sites_by_task(wrong, off)],
        )
    return report


def calibration():
    h = frame()
    start = clock()
    y, meta = load("train")
    prior = train(y, meta["offsets"], h)
    np.savez(PRIOR, **prior)
    info = dict(fit_s=clock() - start, sha256=digest(PRIOR), bytes=PRIOR.stat().st_size)
    for v in ("original", "edited"):
        y, meta = load("dev", v)
        info[v] = measure(y, meta["offsets"], h, prior)
        print(v, info[v], flush=True)
    save_json(INFO, info)


if __name__ == "__main__":
    calibration()
