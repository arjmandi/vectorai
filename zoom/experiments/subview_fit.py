"""Two fits from each initialization on the frozen calibration articles. No validation reads."""

import math
import sys
import time
from itertools import islice

import numpy as np
import torch

from src.data import OUT
from src.subview_net import Reader, objective

from .common import write
from .subview_build import FIT, packed

SEEDS = (1573, 2081)
EPOCHS = 12
FITS = ("whole", "paths")
SIGNALS = ("atom", "whole", "count", "size", "pairs")
TRAIN = ("h", "d", "grade", "target")


def model_file(mode, seed):
    return OUT / f"subview-{mode}-{seed}.npz"


def restore(mode, seed):
    net = Reader()
    with np.load(model_file(mode, seed)) as d:
        net.load_state_dict({k: torch.from_numpy(d[k]) for k in d.files})
    return net.eval()


def batch(records, training=True):
    """Pad only within groups. No candidate can see another article."""
    widths = np.array([len(r["size"]) for r in records])
    ptr = np.r_[0, widths.cumsum()]
    n = sum(widths)
    w = max(r["size"].shape[1] for r in records)
    values = {}
    for k in SIGNALS + (TRAIN if training else ()):
        if k not in ("atom", "size", "pairs", "h", "d"):
            values[k] = np.concatenate([r[k] for r in records])
        else:
            shape = [n, w]
            if k in ("pairs", "d"):
                shape.append(w)
            if k == "atom":
                shape.append(records[0]["atom"].shape[2])
            a = np.zeros(shape, records[0][k].dtype)
            for i, z in enumerate(records):
                u = z[k].shape[1]
                end = u if k in ("pairs", "d") else None
                if end is None:
                    a[ptr[i] : ptr[i + 1], :u] = z[k]
                else:
                    a[ptr[i] : ptr[i + 1], :u, :end] = z[k]
            values[k] = a
    values["group"] = np.repeat(np.arange(len(records)), widths)
    values["widths"] = widths
    return {k: torch.from_numpy(v) for k, v in values.items()}


def moments(rows):
    out = {}
    for feature, name in (("unit", "atom"), ("view", "whole")):
        total = first = second = 0.0
        for _, _, _, data in rows:
            x = data[name]
            if name == "atom":
                keep = np.arange(x.shape[1])[None, :] < data["count"][:, None]
                # Deterministic sub-sample of group measurements to reduce scratch space.
                x = x[keep][::7]
            x = x.astype(float)
            total += len(x)
            first += x.sum(0)
            second += (x * x).sum(0)
        mu = first / total
        sd = np.sqrt(np.maximum(0.0, second / total - mu * mu))
        out[feature + "_mean"] = torch.from_numpy(mu.astype("f"))
        out[feature + "_sd"] = torch.from_numpy(sd.clip(1e-4).astype("f"))
    return out


def minibatches(rows, seed):
    gen = np.random.default_rng(seed)
    groups = []
    for level, size in enumerate((16, 8, 4)):
        indices = [i for i, (_, _, j, _) in enumerate(rows) if j == level]
        gen.shuffle(indices)
        groups.extend(indices[a : a + size] for a in range(0, len(indices), size))
    gen.shuffle(groups)
    return groups


def train(rows, norm, seed, mode, log, smoke=False):
    torch.manual_seed(seed)
    model = Reader()
    for name, value in norm.items():
        getattr(model, name).copy_(value)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.025)
    count = sum(p.numel() for p in model.parameters())
    epochs = 2 if smoke else EPOCHS
    for epoch in range(epochs):
        start = time.perf_counter()
        order = minibatches(rows, seed * 100 + epoch)
        history = []
        for j, g in enumerate(order):
            progress = (epoch + j / len(order)) / epochs
            lr = (
                0.0015
                * min(1.0, 0.1 + progress / 0.04)
                * (0.15 + 0.85 * math.cos(0.5 * math.pi * progress) ** 2)
            )
            opt.param_groups[0]["lr"] = lr
            x = batch([rows[i][3] for i in g])
            opt.zero_grad(set_to_none=True)
            out = model(x)
            loss, whole = objective(out, x, mode == "paths")
            loss.backward()
            norm_step = torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=0.2, error_if_nonfinite=True
            )
            opt.step()
            history.append([float(loss.detach()), float(whole), float(norm_step.detach())])
        avg = np.mean(history, axis=0)
        bill = time.perf_counter() - start
        row = dict(
            seed=seed,
            fit=mode,
            epoch=epoch + 1,
            groups=len(rows),
            steps=len(order),
            parameters=count,
            loss=avg[0],
            primary=avg[1],
            grad=avg[2],
            seconds=bill,
        )
        log.append(row)
        print(
            seed,
            mode,
            epoch + 1,
            len(order),
            round(row["loss"], 6),
            round(row["primary"], 6),
            round(bill, 2),
            flush=True,
        )
        if not smoke:
            write("subview_fit", log)
    if not smoke:
        np.savez(
            model_file(mode, seed), **{k: v.detach().numpy() for k, v in model.state_dict().items()}
        )
        saved = restore(mode, seed)
        with torch.no_grad():
            a = model.eval()(x)
            b = saved(x)
            for k in a:
                if not torch.equal(a[k], b[k]) or not torch.isfinite(b[k]).all():
                    raise ArithmeticError("Unstable serialization")


def main(smoke):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    begin = time.perf_counter()
    rows = list(islice(packed(FIT), 96 if smoke else None))
    if not smoke and (len(rows) != 3789 or sum(len(d["grade"]) for *_, d in rows) != 106131):
        raise ValueError("Incomplete fitting data")
    norm = moments(rows)
    print("prepared", len(rows), round(time.perf_counter() - begin, 3), flush=True)
    stats = []
    for seed in SEEDS[:1] if smoke else SEEDS:
        for mode in FITS:
            train(rows, norm, seed, mode, stats, smoke)


if __name__ == "__main__":
    main("smoke" in sys.argv)
