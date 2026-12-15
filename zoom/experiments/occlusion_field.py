"""Measure how much each individual attention head would change its mixed values."""

import sys
from time import perf_counter

import numpy as np
import torch

from src.edge_data import inputs
from src.edge_reader import Packing, Reader, pack
from src.occlusion_field import Source, encode

from .common import write
from .edge_fit import margins
from .occlusion_write import checkpoint, where


def file(split, start):
    return where(split) / f"curve{start:03d}.npz"


def read(split, start, stop):
    with np.load(file(split, start)) as f:
        return [Source(f[f"s{i}"], f[f"v{i}"], f[f"f{i}"]) for i in range(start, stop)]


def main(job):
    if job not in ("pilot", "dev", "test"):
        raise ValueError("Check split")
    if job == "test":
        for key in ("OCCLUSION-PLAN", "OCCLUSION-READY"):
            checkpoint(key)
    where(job).mkdir(exist_ok=True)
    split = "dev" if job == "pilot" else job
    docs = inputs(split)
    n = 6 if job == "pilot" else len(docs)
    ptr, raw = margins(split)
    torch.set_num_threads(1)
    model = Reader()
    log = []
    t = perf_counter()
    for start in range(0, n, 10):
        chunks = {}
        for i in range(start, min(n, start + 10)):
            record = pack(docs[i], Packing())
            a = perf_counter()
            estimate, cache, att, y = encode(model, record)
            spent = perf_counter() - a
            original = raw[ptr[i] : ptr[i + 1]]
            if not np.array_equal(y.numpy(), original):
                raise ArithmeticError(
                    (
                        "Marker collection changed reader",
                        i,
                        float(np.max(np.abs(y.numpy() - original))),
                    )
                )
            del cache, att, y
            chunks[f"s{i}"] = estimate.lines
            chunks[f"v{i}"] = estimate.fields
            chunks[f"f{i}"] = estimate.shared
            log.append(
                dict(
                    article=i,
                    seconds=spent,
                    lines=len(estimate.lines),
                    elements=estimate.fields.size,
                    entries=estimate.shared.size,
                    peak=estimate.fields[:, :, :, 0, 1].max(),
                    motion=estimate.fields[:, :, :, 2, 1].max(),
                )
            )
        path = file(job, start)
        tmp = path.with_suffix(".stage.npz")
        np.savez_compressed(tmp, **chunks)
        tmp.replace(path)
        print(job, len(log), round(perf_counter() - t, 3), flush=True)
    write(f"occlusion_{job}_fields", log)


if __name__ == "__main__":
    main(sys.argv[1])
