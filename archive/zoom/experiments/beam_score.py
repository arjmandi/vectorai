"""Measure the released two-hop search. Store logits once for adaptive-control replay."""

import argparse
import time

import mlx.core as mx
import numpy as np

from src.beam import ROOT, Beam
from src.data import RESULTS, key

from .beam_inputs import Pool
from .common import write


def predict(net, pool, indices, stage, first=None, batch=12):
    vectors = []
    for i in indices:
        n = pool.n[i]
        if n == 2:
            continue
        if stage == 1:
            vectors.extend((i, j, -1) for j in range(n))
        else:
            assert first is not None
            a, b = np.argsort(-first[i, :n], kind="stable")[:2]
            vectors.extend((i, a, j) for j in range(n) if j != a)
            vectors.extend((i, b, j) for j in range(n) if j != a and j != b)
    if not vectors:
        return [], [], dict(inputs=0, tokens=0, seconds=0.0)
    mx.synchronize()
    start = time.perf_counter()
    inputs = [pool.sequence(*x) for x in vectors]
    z = net.run(inputs, stage, batch=batch)
    mx.synchronize()
    elapsed = time.perf_counter() - start
    return vectors, z, dict(inputs=len(inputs), tokens=sum(map(len, inputs)), seconds=elapsed)


def trial(split, model, block, n, batch):
    pool = Pool(split)
    which = np.array(sorted(range(len(pool.n)), key=lambda i: key("beam:" + split + ":" + str(i))))
    if n:
        which = which[:n]
    name = "beam_" + split + ("_pilot" + str(n) if n else "")
    target = ROOT / (name + ".npz")
    if target.exists():
        with np.load(target) as f:
            assert np.array_equal(f["which"], which)
            a = f["first"]
            b = f["second"]
            log = f["log"].tolist()
    else:
        a = np.full((len(pool.n), 10), -np.inf, "f")
        b = np.full((len(pool.n), 10, 10), -np.inf, "f")
        log = []
    assert not len(log) % 2
    for start in range(sum(int(x[1]) for x in log[::2]), len(which), block):
        rows = which[start : start + block]
        for stage in [1, 2]:
            vectors, z, stat = predict(model, pool, rows, stage, a, batch)
            if stage == 1:
                for (i, j, _), v in zip(vectors, z, strict=True):
                    a[i, j] = v
            else:
                for (i, j, later), v in zip(vectors, z, strict=True):
                    b[i, j, later] = v
            log.append([start, len(rows), stage, *stat.values()])
            print(
                name,
                start,
                len(rows),
                stage,
                stat["inputs"],
                stat["tokens"],
                round(stat["seconds"], 2),
                round(sum(z[-1] for z in log), 1),
                flush=True,
            )
        tmp = target.with_suffix(".next.npz")
        np.savez(tmp, which=which, first=a, second=b, log=np.asarray(log))
        tmp.replace(target)
    assert np.isfinite(a[which]).sum() == sum(v if v > 2 else 0 for v in pool.n[which])
    assert np.isfinite(b[which]).sum() == sum(2 * v - 3 if v > 2 else 0 for v in pool.n[which])
    data = np.load(RESULTS / f"hot_{split}_predictions.npz")
    assert np.array_equal(pool.n, data["n"])
    gold = data["y"]
    rows = []
    for method in ["top2", "beam1", "beam2"]:
        ordered = np.argsort(-a[which], axis=1, kind="stable")
        m = ordered[:, 0]
        if method == "top2":
            ids = ordered[:, :2]
            count = pool.n[which] * (pool.n[which] > 2)
        elif method == "beam1":
            ids = np.column_stack([m, b[which, m].argmax(1)])
            count = (2 * pool.n[which] - 1) * (pool.n[which] > 2)
        else:
            ids = np.column_stack(
                np.unravel_index(b[which].reshape(len(which), -1).argmax(1), (10, 10))
            )
            count = (3 * pool.n[which] - 3) * (pool.n[which] > 2)
        ids[pool.n[which] == 2] = [0, 1]
        hits = gold[which[:, None], ids].sum(1)
        rec = dict(
            method=method,
            n=len(which),
            pair_em=(hits == 2).mean(),
            pair_f1=hits.mean() / 2.0,
            mean_inputs=count.mean(),
        )
        print(name, rec, flush=True)
        rows.append(rec)
    write(name, rows)
    cols = ["row", "cases", "stage", "inputs", "tokens", "seconds"]
    write(name + "_timing", [dict(zip(cols, y, strict=True)) for y in log])
    np.savez_compressed(
        RESULTS / (name + ".npz"), which=which, first=a[which], second=b[which], n=pool.n[which]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("splits", nargs="+", choices=["tune", "test"])
    p.add_argument("--block", type=int, default=128)
    p.add_argument("--n", type=int, default=0)
    p.add_argument("--batch", type=int, default=12)
    opts = p.parse_args()
    network = Beam()
    for data in opts.splits:
        trial(data, network, opts.block, opts.n, opts.batch)
