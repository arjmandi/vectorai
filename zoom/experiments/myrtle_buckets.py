"""Numerical check of a long training batch with repeated relative position buckets."""

import hashlib

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from src.guten import check
from src.myrtle import SEED, schedule
from src.myrtle_data import Panel, origin
from src.myrtle_net import Reader, objective
from src.velocity_store import check_seals

from .common import write
from .lilac_inputs import dataset


def run():
    check_seals("MYRTLE-INPUTS", "MYRTLE-NET", "MYRTLE-PULLBACK-PLAN", "MYRTLE-EARLY")
    origin()
    mx.set_cache_limit(160 * 1024**2)
    mx.random.seed(SEED)
    p = Panel.load("train")
    jobs, _ = next(schedule(dataset("train"), p))
    s = p.length
    ix, y, perm = jobs[np.argmax([s[t].max() for t, _, _ in jobs])]
    x = tuple(mx.array(u) for u in p.inputs(ix))
    model = Reader()
    model.eval()
    mx.eval(model.parameters())
    repeated = 0
    for n in range(8, 513, 8):
        a, b, d = model.base.positions(n)
        for val, sign in ((a, -1), (b, 1)):
            arr = np.asarray(val)
            diff = np.diff(arr, axis=-1) * sign
            check((diff >= 0).all() and arr.min() >= 0 and arr.max() < 2 * d)
            repeated += int((diff == 0).sum())
    check(repeated > 0)
    step = nn.value_and_grad(model, objective)
    records = []
    for i in range(4):
        value, g = step(model, x, mx.array(y), mx.array(perm), "joint")
        mx.eval(value, g)
        h = hashlib.sha256()
        for k, r in sorted(tree_flatten(g)):
            h.update(k.encode())
            vals = np.asarray(r)
            check(np.isfinite(vals).all())
            h.update(vals.tobytes())
        records.append(
            dict(
                trial=i,
                rows=len(ix),
                width=x[0].shape[1],
                buckets=repeated,
                loss=float(value.item()),
                arrays=len(tree_flatten(g)),
                sha=h.hexdigest(),
            )
        )
        print(records[-1], flush=True)
    check(len({r["sha"] for r in records}) == 1)
    write("myrtle_buckets", records)


if __name__ == "__main__":
    run()
