"""Compute counterfactual responses without opening any real paid observations."""

import argparse
import time

import numpy as np

from src.admission_values import archive
from src.data import CACHE

from .bid_fit import Sensor, features
from .common import write
from .conditional_fit import ensemble
from .fragment_design import cache
from .fragment_fit import rows
from .hop_data import titles

HOME = CACHE / "admissions"


def book(j):
    return HOME / f"interventions-{j}.npz"


def prepare(net, tree, j):
    t0 = time.perf_counter()
    with np.load(cache(j)) as c:
        ids = c["ids"]
    z = rows(j, "full")
    raw = net.prior(z)
    feat = features(raw, z)
    prior = net.adjust(raw)
    t1 = time.perf_counter()
    data = archive(net, tree, z, feat, prior)
    t2 = time.perf_counter()
    np.savez(book(j), **data, ids=ids)
    return dict(book=j, n=len(z), init=t1 - t0, compute=t2 - t1, size=book(j).stat().st_size)


def main(part):
    net = Sensor("full")
    tree = ensemble()
    HOME.mkdir(exist_ok=True)
    stats = []
    for j in titles(part):
        info = prepare(net, tree, j)
        stats.append(info)
        write(f"admission_bank_{part}", stats)
        print(info, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["val", "test"])
    main(p.parse_args().part)
