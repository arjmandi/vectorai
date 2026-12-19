"""Direct interval comparator with the frozen whole-article inputs. Training references only."""

import math
import sys
import time
from itertools import islice

import numpy as np
import torch

from src.data import OUT
from src.route_net import Intervals, loss

from .common import write
from .subview_fit import EPOCHS, FIT, SEEDS, batch, minibatches, moments, packed


def path(seed):
    return OUT / f"route-direct-{seed}.npz"


def restore(seed):
    net = Intervals()
    with np.load(path(seed)) as d:
        net.load_state_dict({k: torch.from_numpy(d[k]) for k in d.files})
    return net.eval()


def train(rows, norm, seed, stats, smoke):
    torch.manual_seed(seed)
    net = Intervals()
    for name, value in norm.items():
        getattr(net, name).copy_(value)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.025)
    epochs = 2 if smoke else EPOCHS
    for epoch in range(epochs):
        start = time.perf_counter()
        order = minibatches(rows, seed * 100 + epoch)
        history = []
        for j, g in enumerate(order):
            progress = (epoch + j / len(order)) / epochs
            opt.param_groups[0]["lr"] = (
                0.0015
                * min(1.0, 0.1 + progress / 0.04)
                * (0.15 + 0.85 * math.cos(0.5 * math.pi * progress) ** 2)
            )
            x = batch([rows[i][3] for i in g])
            opt.zero_grad(set_to_none=True)
            out = net(x)
            value, risk = loss(out, x)
            value.backward()
            step = torch.nn.utils.clip_grad_norm_(net.parameters(), 0.2, error_if_nonfinite=True)
            opt.step()
            history.append([float(value.detach()), float(risk), float(step.detach())])
        cost = time.perf_counter() - start
        train, squares, gradient = np.mean(history, 0)
        print(seed, epoch + 1, round(train, 5), round(squares, 5), round(cost, 3), flush=True)
        stats.append(
            dict(
                seed=seed,
                epoch=epoch + 1,
                steps=len(order),
                parameters=sum(p.numel() for p in net.parameters()),
                loss=train,
                interval=squares,
                gradient=gradient,
                seconds=cost,
            )
        )
        if not smoke:
            write("route_fit", stats)
    if not smoke:
        np.savez(path(seed), **{k: v.detach().numpy() for k, v in net.state_dict().items()})
        with torch.no_grad():
            if not torch.equal(net.eval()(x)["curve"], restore(seed)(x)["curve"]):
                raise ArithmeticError("Saved model differs from final state")


def run(smoke):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = list(islice(packed(FIT), 96 if smoke else None))
    if not smoke and (len(rows) != 3789 or sum(len(d["grade"]) for *_, d in rows) != 106131):
        raise ValueError("Incomplete fit")
    norm = moments(rows)
    stats = []
    for seed in SEEDS[:1] if smoke else SEEDS:
        train(rows, norm, seed, stats, smoke)


if __name__ == "__main__":
    run("smoke" in sys.argv)
