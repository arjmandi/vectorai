"""Both directions of a direct second-hop probe. No teacher-gated candidate selection."""

import argparse
import time

import mlx.core as mx
import numpy as np

from src.beam import ROOT, Beam
from src.data import CACHE, RESULTS

from .beam_inputs import Pool
from .common import write


def permutations(pool, split):
    with np.load(CACHE / f"joint-pair-{split}.npz") as f:
        n = f["lengths"]
        pairs = f["pairs"].astype(int)
    ordered = np.stack([pairs, pairs[..., ::-1]], axis=2)
    assert np.array_equal(n, np.minimum(4, pool.n * (pool.n - 1) // 2))
    valid = (np.arange(4)[None, :] < n[:, None]) & (pool.n[:, None] > 2)
    # Padded pairs of size two are never sent through the expensive model.
    return ordered, np.repeat(valid[:, :, None], 2, axis=2)


def main(split, net, batch=12, block=128):
    pool = Pool(split)
    pairs, valid = permutations(pool, split)
    where = np.where(valid)
    i, j, d = where
    a, b = pairs[where].T
    with np.load(ROOT / f"beam_{split}.npz") as base:
        assert int(base["log"][::2, 1].sum()) == len(pool.n)
        old = base["second"]
        which = base["which"]
    known = np.full_like(valid, False)
    known[where] = np.isfinite(old[i, a, b])
    path = ROOT / f"direct_{split}.npz"
    logs = []
    if path.exists():
        with np.load(path) as x:
            logits = x["logits"]
            assert np.array_equal(x["known"], known)
            logs = x["log"].tolist()
    else:
        logits = np.full(valid.shape, np.nan, "f")
        logits[where] = old[i, a, b]
    # Only skip an identical directed input. This avoids duplicate audit computation.
    # Work in the deployed route is independently counted even on those examples.
    for u in range(sum(int(v[1]) for v in logs), len(which), block):
        rows = which[u : u + block]
        r, c, t = np.where((valid & ~known)[rows])
        q = rows[r]
        first, second = pairs[q, c, t].T
        start = time.perf_counter()
        seq = [pool.sequence(h, pos, k) for h, pos, k in zip(q, first, second, strict=True)]
        scores = net.run(seq, 2, batch)
        mx.synchronize()
        logits[q, c, t] = scores
        logs.append([u, len(rows), len(q), sum(map(len, seq)), time.perf_counter() - start])
        print(split, *logs[-1], round(sum(v[-1] for v in logs), 1), flush=True)
        dest = path.with_suffix(".temporary.npz")
        np.savez(dest, logits=logits, known=known, log=np.asarray(logs))
        dest.replace(path)
    assert np.array_equal(np.isfinite(logits), valid)
    cols = ["row", "cases", "computed", "tokens", "seconds"]
    write("beam_direct_" + split + "_timing", [dict(zip(cols, y, strict=True)) for y in logs])
    np.savez_compressed(
        RESULTS / f"beam_direct_{split}.npz", logits=logits, known=known, valid=valid, pairs=pairs
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("splits", nargs="+", choices=["tune", "test"])
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--block", type=int, default=128)
    options = p.parse_args()
    network = Beam()
    for part in options.splits:
        main(part, network, options.batch, options.block)
