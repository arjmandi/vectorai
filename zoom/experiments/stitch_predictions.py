"""Independent PyTorch replay. Only a separate, live call can measure service time."""

import argparse
import hashlib
import time

import numpy as np
import torch
from safetensors.torch import load_file

from src.address_kernel import kernel
from src.data import CACHE

from .aperture_head import Pairs
from .common import write
from .stitch_net import FOLDER, MAIN, Reader, get_batch
from .stitch_train import chunks, path


def rows_for(split):
    # Same deterministic slice as all other comparisons for the large reader.
    with np.load(CACHE / f"{split}-reader-cache.npz") as f:
        return np.unique(f["values"][:, 0].astype(int))


def regions(mask, rank):
    return np.column_stack(
        [np.arange(len(rank)), np.ones(len(rank)), mask.sum(1) + 1, rank, np.zeros(len(rank))]
    ).astype("i")


def output(split, cut=MAIN):
    return FOLDER / f"{split}_responses_{cut}.npz"


def prepared(cut=MAIN):
    f = path(cut)
    net = Reader(cut, initialize=False)
    net.load_state_dict(load_file(str(f)))
    return net.eval(), hashlib.sha256(f.read_bytes()).hexdigest()


@torch.inference_mode()
def forecast(split, cut=MAIN, batch=32, limit=None, precision=8):
    net, digest = prepared(cut)
    x = Pairs(split)
    rows = rows_for(split)[:limit]
    n = len(rows)
    k = x.ids.shape[1]
    i, j = np.indices((n, k))
    rank = np.column_stack([rows[i.ravel()], x.ids[rows].ravel(), i.ravel(), j.ravel()])
    z = np.full((n, k, 6), np.nan, "f")
    work = chunks(x, rank, batch)
    t = time.perf_counter()
    for ix, data in enumerate(work, 1):
        inputs = get_batch(x, data, labels=False)
        out = net(*inputs, bits=precision).numpy()
        area = regions(inputs[3].numpy(), data[:, 3])
        z[data[:, 2], data[:, 3]] = kernel().decode(out, area, 30)
        if ix % 200 == 0:
            print(split, ix, len(work), round(time.perf_counter() - t, 3), flush=True)
    elapsed = time.perf_counter() - t
    assert np.all(z[:, :, 0] == np.arange(k))
    assert np.isfinite(z).all() and (z[:, :, 2] > z[:, :, 1]).all()
    result = dict(
        split=split,
        cut=cut,
        bits=precision,
        batch=batch,
        n=n,
        pairs=n * k,
        seconds=elapsed,
        digest=digest,
    )
    print(result, flush=True)
    if limit is None:
        f = output(split, cut)
        with f.with_suffix(".part").open("wb") as stream:
            np.savez(stream, raw=z, rows=rows, ids=x.ids[rows], digest=digest, bits=precision)
        f.with_suffix(".part").replace(f)
        write(f"stitch_{cut}_predictions_{split}", [result])
    return z


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("splits", nargs="+", choices=("tune", "check", "test", "adv"))
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--cut", type=int, default=MAIN)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    for name in args.splits:
        forecast(name, args.cut, args.batch, 24 if args.smoke else None)
