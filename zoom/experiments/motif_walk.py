"""Compute clue transitions for each title without access to any support labels."""

import sys
import time

import numpy as np

from src.motif_walk import Network, displays

from .common import write
from .motif_data import HOME, location
from .motif_fit import prediction
from .volume_data import full, titles


def jumps(j):
    return HOME / f"views-{j}.npy"


def prepare(j):
    start = time.perf_counter()
    x = full(j)
    with np.load(location(j)) as v, np.load(prediction(j)) as f:
        ids = v["ids"]
        logits = v["logits"]
        match = np.unpackbits(v["match"], axis=2).astype(bool)
        term = v["keep"]
        valid = v["present"]
        common = f["common"]
    a = time.perf_counter()
    law = Network(x["docs"])
    b = time.perf_counter()
    y = []
    total = 0
    forecasts = []
    for args in zip(ids, logits, match, term, common, valid, x["questions"], strict=True):
        trace, edges = law.walk(*args)
        y.append(displays(trace))
        total += edges
        forecasts.append(trace[:, [1, 3], :, :].sum(2))
    arr = np.stack(y)
    assert arr.shape == (*ids.shape, 6, 3, 4)
    if not np.isfinite(arr).all() or arr.min() < 0 or arr.max() > 1.00001:
        raise ArithmeticError("Invalid accumulated features")
    c = time.perf_counter()
    np.save(jumps(j), arr)
    stop = time.perf_counter()
    mass = np.stack(forecasts).mean(0)
    return dict(
        book=j,
        n=len(y),
        terms=len(law.roots),
        edges=total,
        load=a - start,
        init=b - a,
        walk=c - b,
        save=stop - c,
        bytes=jumps(j).stat().st_size,
        **{
            f"mass_{m}_{step}_{k}": mass[i, u, k]
            for i, m in enumerate(("all", "top", "mixed"))
            for u, step in enumerate((1, 3))
            for k in range(4)
        },
    )


def build(part):
    records = []
    for j in titles(part):
        value = prepare(j)
        print(j, round(value["walk"], 2), round(value["mass_mixed_1_0"], 3), flush=True)
        records.append(value)
        write(f"motif_walk_{part}", records)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        build(job)
