"""Portable text reader. It needs one record, a public classifier and optional fixed prior."""

import encodings.cp437  # noqa: F401
import io
import os
import sys
from pathlib import Path

import modulated
import numpy as np
import partition
import record
import word_prefix


def decode(wire, prior=None):
    if wire[:4] == modulated.MAGIC:
        return modulated.solve(wire, **prior)[0]
    if wire[:4] == partition.MAGIC:
        count = partition.HEADER.unpack_from(wire)[5]
        table = prior.astype(float)
        return partition.solve(wire, **{f"task0_{count}": table})[0]
    if wire[:4] == word_prefix.MAGIC:
        return word_prefix.solve(wire, prior)
    if prior is not None:
        raise ValueError("Unexpected shared weights")
    return record.restore(wire)[0]


def classify(z, model):
    available = np.flatnonzero(model[-1] > -1e7)
    weights = model[:, available].astype(float)
    return np.concatenate(
        [
            available[np.argmax(block @ weights[:-1] + weights[-1], axis=1)]
            for block in (z[j : j + 512] for j in range(0, len(z), 512))
        ]
    )


def main():
    np.savez(io.BytesIO(), dummy=1)
    np.random.default_rng(85531)
    root = Path.cwd()

    def audit(event, args):
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            if Path(os.fsdecode(args[0])).resolve().parent != root:
                raise RuntimeError("Attempted undeclared access")
        if event in ("os.system", "subprocess.Popen", "socket.connect"):
            raise RuntimeError("Network and subprocesses disabled")

    sys.addaudithook(audit)
    wire = Path("record.bin").read_bytes()
    model = np.load("decoder.npy", allow_pickle=False)
    prior = None
    if Path("public.npz").exists():
        with np.load("public.npz", allow_pickle=False) as dat:
            prior = dict(dat)
    elif Path("public.npy").exists():
        prior = np.load("public.npy", allow_pickle=False)
    z = decode(wire, prior)
    if z.shape[1] != 24 or not np.isfinite(z).all():
        raise ValueError("Invalid trajectory")
    prediction = classify(z, model)
    np.savez(sys.stdout.buffer, z=z, prediction=prediction)
