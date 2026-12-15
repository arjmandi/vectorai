"""Run all required inference windows once. Scores stay outside the repository."""

import argparse
import time

import mlx.core as mx
import numpy as np

from src.entailment import Entailment

from .common import write
from .nli_setup import HOME


def run(net, name, block, batch):
    with np.load(HOME / (name + "-inputs.npz")) as d:
        raw = d["token"]
        ptr = d["ptr"]
    length = np.diff(ptr)
    output = HOME / (name + "-logits.npy")
    k = len(length)
    intermediate = HOME / (name + "-pending.npy")
    values = np.load(intermediate) if intermediate.exists() else np.full((k, 3), np.nan, "f")
    assert values.shape == (k, 3)
    records = []
    started = time.perf_counter()
    for a in range(0, k, block):
        b = min(k, a + block)
        if np.isfinite(values[a:b]).all():
            continue
        start = time.perf_counter()
        parts = [raw[ptr[i] : ptr[i + 1]] for i in range(a, b)]
        values[a:b] = net.run(parts, batch=batch)
        mx.synchronize()
        seconds = time.perf_counter() - start
        row = dict(first=a, stop=b, n=b - a, tokens=int(length[a:b].sum()), seconds=seconds)
        records.append(row)
        print(name, a, b, k, round(seconds, 2), round(time.perf_counter() - started, 1), flush=True)
        if len(records) % 4 == 0:
            with intermediate.with_suffix(".part").open("wb") as file:
                np.save(file, values)
            intermediate.with_suffix(".part").replace(intermediate)
    assert np.isfinite(values).all()
    np.save(output, values)
    intermediate.unlink(missing_ok=True)
    if records:
        write("nli_" + name + "_infer", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--block", type=int, default=4096)
    p.add_argument("names", nargs="+")
    a = p.parse_args()
    network = Entailment()
    for name in a.names:
        run(network, name, a.block, a.batch)
