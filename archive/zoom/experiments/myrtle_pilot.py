"""Read the same training rows alone and batched, then perform a few gradient updates."""

from time import perf_counter as clock

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten

from src.data import RESULTS
from src.guten import check
from src.myrtle import SEED, schedule
from src.myrtle_data import Panel, origin
from src.myrtle_net import Reader, objective
from src.sumac_data import table
from src.velocity_store import check_seals

from .common import write
from .lilac_inputs import dataset


def run():
    check_seals("MYRTLE-FIT-PLAN", "MYRTLE-INPUTS", "MYRTLE-INPUT-CODE")
    origin()
    mx.random.seed(SEED)
    mx.set_cache_limit(160 * 1024**2)
    p = Panel.load("train")
    jobs, _ = next(schedule(dataset("train"), p))
    model = Reader()
    mx.eval(model.parameters())
    count = sum(v.size for _, v in tree_flatten(model.parameters()))
    check(100000 < count < 3000000)
    print("jobs", len(jobs), count, flush=True)
    opt = optim.AdamW(learning_rate=1.5e-4, weight_decay=0.01)
    step = nn.value_and_grad(model, objective)
    lengths = p.length
    size = np.array([lengths[t].max() * len(t) for t, _, _ in jobs])
    seq = np.argsort(size)
    chosen = [seq[len(seq) // 2], seq[-1], seq[0], *range(9)]
    result = []
    for j, k in enumerate(chosen):
        ix, y, perm = jobs[k]
        ids, mask = p.inputs(ix)
        x = mx.array(ids), mx.array(mask)
        model.eval()
        z = np.asarray(model(*x))
        delta, labels = 0.0, 0
        if j == 0:
            baseline = model.base.logits(ids, mask)[:, [0, 2, 1]]
            delta = float(np.abs(baseline - z).max())
            labels = int((baseline.argmax(1) != z.argmax(1)).sum())
            check(delta < 0.10 and labels == 0)
        flipped = np.asarray(model(*[mx.array(u[::-1].copy()) for u in (ids, mask)]))[::-1]
        a = float(np.abs(z - flipped).max())
        i = mask.sum(1).argmin()
        singleton = np.asarray(model(*[mx.array(u) for u in p.inputs(ix[i : i + 1])]))
        b = float(np.abs(z[i] - singleton[0]).max())
        print("compare", j, ids.shape, delta, labels, a, b, flush=True)
        check(a < 0.03 and b < 0.15)
        model.train()
        t = clock()
        value, grad = step(model, x, mx.array(y), mx.array(perm), "joint")
        grad, norm = optim.clip_grad_norm(grad, 1.0)
        opt.update(model, grad)
        mx.eval(value, norm, model.parameters(), opt.state)
        elapsed = clock() - t
        loss = float(value.item())
        g = float(norm.item())
        check(np.isfinite(loss + g) and g > 0)
        q = float(mx.linalg.norm(grad["delta"][0]["q"]["up"]).item())
        v = float(mx.linalg.norm(grad["delta"][7]["v"]["up"]).item())
        check(q > 0 and v > 0)
        print(
            "step",
            j,
            len(ids),
            ids.shape[1],
            loss,
            g,
            q,
            v,
            round(elapsed, 4),
            mx.get_peak_memory(),
            flush=True,
        )
        result.append(
            dict(
                step=j + 1,
                rows=len(ids),
                tokens=mask.sum(),
                pad=mask.size,
                params=count,
                base_error=delta,
                changed=labels,
                permuted=a,
                padding=b,
                loss=loss,
                norm=g,
                query=q,
                value=v,
                seconds=elapsed,
                peak=mx.get_peak_memory(),
            )
        )
    if not (RESULTS / "myrtle_pilot.csv").exists():
        write("myrtle_pilot", result)
    for r, old in zip(result, table("myrtle_pilot"), strict=True):
        for k, v in r.items():
            if k not in ("seconds", "peak"):
                check(np.isclose(float(old[k]), v, rtol=3e-4, atol=2e-6), str((k, old[k], v)))
    print("verified pilot", len(result), flush=True)


if __name__ == "__main__":
    run()
