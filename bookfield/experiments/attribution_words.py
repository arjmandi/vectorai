"""Read all positions from the three-bit latent alone. No word IDs enter prediction."""

import sys

import numpy as np
import torch

from src.reader import predict
from src.tokenflow import index, table, unpack

from .attribution import NODES, check, get, record, verify_plan
from .common import BOOKS, OUT


def decode(address, lookup, weights, vocab, block=4096):
    check(len(lookup) == 4096 and address.ndim == 2)
    check(all(np.isfinite(x).all() for x in (lookup, weights, vocab)), "Invalid model input")
    result = []
    for i in range(0, len(address), block):
        x = lookup[address[i : i + block]]
        y = x @ weights[:-1] + weights[-1]
        check(np.isfinite(y).all(), "Invalid decoder coordinates")
        ids = predict(y, vocab)
        check((ids >= 0).all() and (ids < len(vocab)).all() and len(vocab) < 65536)
        result.append(ids.astype("<u2"))
    return np.concatenate(result)


def run(mode):
    verify_plan()
    torch.set_num_threads(1)
    w = np.load(OUT / "probe.npy")
    vocab = np.load(OUT / "dictionary.npy")
    direct = get("direct_probe")["weights"]
    check(direct.shape == w.shape == (385, 384))
    for b in BOOKS:
        with np.load(OUT / f"{b}-latent.npz") as f:
            address = index(unpack(f["packed"], 3, 384), 3)
            offsets = f["offsets"].astype("i8")
        check(offsets[-1] == len(address) and address.max() < 4096)
        result = dict(offsets=offsets)
        for tag, method, nodes, probe in [
            ("identity", "identity", 33, direct),
            ("frozen", "identity", 33, w),
            ("equilibrium", "exact", 33, w),
            *((f"learned{r}", "learned", r, w) for r in NODES),
        ]:
            lookup = table(3, nodes, method)
            result[tag] = decode(address, lookup, probe, vocab)
            print(b, tag, len(result[tag]), flush=True)
        record("words_" + b, result, mode)


if __name__ == "__main__":
    run(sys.argv[1])
