"""Make one unlabeled path design for each complete volume."""

import sys
import time

import numpy as np

from src.path_inputs import MATCHES, descriptors

from .common import write
from .hop_data import titles
from .volume_data import BASE, full

STORE = BASE / "explanations"
WIDTH = 512


def location(j):
    return STORE / f"inputs-{j}.npz"


def prepare(j):
    start = time.perf_counter()
    x = full(j)
    with np.load(BASE / f"scores-{j}.npz") as f:
        scores = {name: f[name] for name in MATCHES}
    with np.load(BASE / f"colbert-{j}.npz") as fp:
        t = fp["tokens"]
        size = fp["doclength"]
    prep = time.perf_counter()
    a, local, u = descriptors(x["docs"], x["questions"], scores, t, size, WIDTH)
    stop = time.perf_counter()
    tmp = location(j).with_suffix(".tmp.npz")
    np.savez(tmp, ids=a, local=local, channels=u)
    tmp.replace(location(j))
    return dict(
        book=j,
        n=len(a),
        width=a.shape[1],
        docs=len(size),
        features=local.shape[-1],
        channels=u.shape[2],
        parts=u.shape[3],
        load=prep - start,
        compute=stop - prep,
        pack=time.perf_counter() - stop,
        bytes=location(j).stat().st_size,
    )


def read(j):
    with np.load(location(j)) as f:
        return f["ids"], f["local"], f["channels"]


def run(part):
    records = []
    STORE.mkdir(exist_ok=True)
    for j in titles(part):
        b = prepare(j)
        print(b, flush=True)
        records.append(b)
    write(f"path_design_{part}", records)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        run(p)
