"""Compute matched weights from only the earlier 1,263 calibration articles."""

import math
import sys
import time
from itertools import islice

import numpy as np
import torch

from src.data import OUT
from src.quotation_net import FITS, Field, loss

from .common import write
from .quotation_build import packed
from .subview_fit import EPOCHS, SEEDS, batch, minibatches, moments


def path(fit, seed):
    return OUT / f"sets-{fit}-{seed}.npz"


def restore(fit, seed):
    model = Field()
    with np.load(path(fit, seed)) as f:
        model.load_state_dict({k: torch.from_numpy(f[k]) for k in f.files})
    return model.eval()


def train(data, norm, mode, seed, stats, smoke):
    torch.manual_seed(seed)
    net = Field()
    for k, v in norm.items():
        getattr(net, k).copy_(v)
    ops = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.025)
    epochs = 1 if smoke else EPOCHS
    for epoch in range(epochs):
        start = time.perf_counter()
        order = minibatches(data, seed * 100 + epoch)
        history = []
        for j, g in enumerate(order):
            progress = (epoch + j / len(order)) / epochs
            ops.param_groups[0]["lr"] = (
                0.0015
                * min(1.0, 0.1 + progress / 0.04)
                * (0.15 + 0.85 * math.cos(0.5 * math.pi * progress) ** 2)
            )
            rows = [data[i][3] for i in g]
            x = batch(rows)
            if mode in ("direct", "sets"):
                for k in ("sets", "credit"):
                    x[k] = torch.from_numpy(np.concatenate([r[k] for r in rows]))
            ops.zero_grad(set_to_none=True)
            out = net(x)
            objective, extra = loss(out, x, mode)
            objective.backward()
            step = torch.nn.utils.clip_grad_norm_(net.parameters(), 0.2, error_if_nonfinite=True)
            ops.step()
            history.append([float(objective.detach()), float(extra.detach()), float(step)])
        seconds = time.perf_counter() - start
        total, inspect, norm_step = np.mean(history, 0)
        print(
            mode, seed, epoch + 1, round(total, 6), round(inspect, 6), round(seconds, 2), flush=True
        )
        stats.append(
            dict(
                fit=mode,
                seed=seed,
                epoch=epoch + 1,
                steps=len(order),
                parameters=sum(v.numel() for v in net.parameters()),
                loss=total,
                monitor=inspect,
                norm=norm_step,
                seconds=seconds,
            )
        )
        if not smoke:
            write("quotation_fit", stats)
    if not smoke:
        np.savez(path(mode, seed), **{k: v.detach().numpy() for k, v in net.state_dict().items()})
        with torch.no_grad():
            a = net.eval()(x)
            b = restore(mode, seed)(x)
        if any(not torch.equal(val, b[k]) or not torch.isfinite(val).all() for k, val in a.items()):
            raise ArithmeticError("Unstable serialization")


def main(smoke):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = list(islice(packed(), 96 if smoke else None))
    if not smoke and (len(rows) != 3789 or sum(len(d["grade"]) for *_, d in rows) != 106131):
        raise ValueError("Incomplete fit")
    norm = moments(rows)
    stats = []
    for seed in SEEDS[:1] if smoke else SEEDS:
        for mode in FITS:
            train(rows, norm, mode, seed, stats, smoke)


if __name__ == "__main__":
    main("smoke" in sys.argv)
