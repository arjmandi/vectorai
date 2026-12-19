"""Frozen rank-law inputs. The synthetic rows are separate from forum rankings."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.brush import PROBE, WIDTH, Artist, artificial, teachings
from src.conserve import ScalarGrid
from src.data import CACHE, OUT
from src.review_gradient import evaluate

from .common import write

STORED = CACHE / "brush"
HERE = CACHE / "conserve"
MODELS = OUT / "brush"
NEW = {"ordinary": 88103, "adverse": 88109, "two": 88117}


def load():
    with np.load(OUT / "forum/access/prior.npz", allow_pickle=False) as f:
        return f["off"][0], f["on"][0]


def readers():
    spec = json.loads((MODELS / "methods.json").read_text())
    return (
        Artist.load("field", MODELS / "field.npz"),
        Artist.load("integral", MODELS / "integral.npz"),
        spec["mean_rate"],
    )


def priors(n, task, seed):
    if task in ("ordinary", "adverse"):
        return artificial(n, task == "adverse", seed)
    if task != "two":
        raise ValueError("Check synthetic family")
    rng = np.random.default_rng(seed)
    ps = []
    for _ in range(n):
        mass = rng.uniform(0.1, 1.0)
        tail = rng.uniform(0.0, 0.3)
        f = rng.uniform(0.45, 0.55)
        q = np.r_[(1 - tail) * np.array([f, 1 - f]), tail * rng.dirichlet(np.full(30, 0.3))]
        rng.shuffle(q)
        ps.append(np.r_[mass * q, 1 - mass])
    return np.array(ps)


def read(task, limit=None):
    f = (HERE if task in NEW else STORED) / (task + ".npz")
    with np.load(f, allow_pickle=False) as blob:
        data = {k: blob[k][:limit] for k in ("p", "g", "v", "y", "probe", "other")}
    return data


def truth(p, a, b):
    t, w = teachings()
    pts = np.r_[t, PROBE]
    values, g = evaluate(p, a, b, np.broadcast_to(pts[:, None], (len(pts), WIDTH)))
    y = np.einsum("ntm,t->nm", g[:, : len(t)], w)
    return dict(
        p=p,
        g=g[:, : len(t)],
        v=values[:, : len(t)],
        y=y,
        probe=g[:, len(t) :],
        other=values[:, len(t) :],
    )


def run():
    HERE.mkdir(exist_ok=True)
    records = []
    a, b = load()
    for task, seed in NEW.items():
        p = priors(1024, task, seed)
        start = clock()
        data = truth(p, a, b)
        elapsed = clock() - start
        md = np.max(abs(data["y"].sum(1) - data["v"][:, -1] + data["v"][:, 0]))
        if md > 1.0e-10:
            raise ArithmeticError("Inconsistent exact teacher")
        np.savez(HERE / (task + ".npz"), **data)
        records.append(dict(task=task, n=len(p), seed=seed, seconds=elapsed, identity=md))
        print(records[-1], flush=True)
    write("conserve_sources", records)


def pilot():
    # The Android forum was used for development in the original experiment.
    a, b = load()
    p = read("android", 48)["p"]
    r = truth(p, a, b)
    grid = ScalarGrid(32, a, b)
    v = grid.constraints(p)
    np.testing.assert_allclose(v.total, r["y"].sum(1), rtol=0.0, atol=1.0e-11)
    print("pilot", len(p), float(np.max(abs(v.initial - r["g"][:, 0]))))


if __name__ == "__main__":
    {"pilot": pilot, "generate": run}[sys.argv[1]]()
