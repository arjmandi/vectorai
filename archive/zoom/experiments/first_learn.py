"""Matched word estimators. Differentiate position, retrieval, generation and deletion signals."""

import argparse
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from .common import write
from .first_pass import BASE, BLOCK, NHEAD, SPLITS, D, path
from .phrase_learn import HOME, Credit, load, pieces

# Every new arm except position has the same 47 shallow word features.
ARMS = {
    "position": ("position",),
    "lexical": ("lexical",),
    "encoder": ("lexical", "short.state"),
    "attention": ("lexical", "short.attention"),
    "effect": ("lexical", "short.movement"),
    "measured": ("lexical", "short.weight"),
    "bart": ("lexical", "short.all"),
    "pegasus": ("lexical", "tiny.all"),
    "both": ("lexical", "short.all", "tiny.all"),
    "joined": ("graph", "short.all", "tiny.all"),
    "soft_graph": ("graph",),
    "soft_bart": ("lexical", "short.all"),
    "soft_pegasus": ("lexical", "tiny.all"),
    "soft_both": ("lexical", "short.all", "tiny.all"),
    "soft_joined": ("graph", "short.all", "tiny.all"),
}


def projected(kind, choice, part, index, ptr):
    with np.load(path(kind, part, index)) as f:
        p = f["ptr"]
        code = f["code"]
        scale = f["scale"]
    if p.shape != ptr.shape or not np.all(np.diff(p) <= np.diff(ptr)):
        raise ValueError("Unexpected token addresses")
    depth = NHEAD[kind]
    n = D + 2
    sel = {
        "all": np.arange(n + 2 * depth),
        "state": np.arange(n),
        "attention": np.r_[0:2, n : n + depth],
        "movement": np.r_[0:2, n + depth : n + depth * 2],
        "weight": np.r_[0:2, n : n + 2 * depth],
    }[choice]
    out = np.zeros((ptr[-1], len(sel)), dtype="f2")
    for j, length in enumerate(np.diff(p)):
        seq = code[p[j] : p[j + 1]]
        out[ptr[j] : ptr[j] + length] = seq[:, sel] * scale[j, sel]
    return out


def read(part, index, arm):
    items = ARMS[arm]
    if items[0] == "graph":
        x, y, ptr, mask = load(part, index)
        size = np.maximum(1, x[:, 37:38].astype("f"))
    else:
        with np.load(HOME / f"full-{part}-{index}.npz") as f:
            ptr = f["ptr"]
            x = f["x"][:, :47]
            mask = f["has"]
            y = f["y"].astype("f")
        size = np.maximum(1, x[:, 37:38].astype("f"))
        if items[0] == "position":
            x = x[:, :19]
        if part == "train":
            y[:, :, 0] /= size
            y[:, :, 3] /= size
    if part == "train" and arm.startswith("soft_"):
        with np.load(BASE / f"labels-{index}.npz") as f:
            assert np.array_equal(f["ptr"], ptr)
            y = f["y"].astype("f")
        y[:, :, 0] /= size
        y[:, :, 3] /= size
    if part == "train":
        assert np.min(y) >= 0 and np.max(y) <= 1.0001
    cols = [x]
    for entry in items[1:]:
        kind, which = entry.split(".")
        cols.append(projected(kind, which, part, index, ptr))
    return np.column_stack(cols), y, ptr, mask, size


class Model(Credit):
    def __init__(self, width):
        super().__init__()
        self.inp = nn.Linear(width, self.inp.out_features)
        self.center = torch.zeros(width)
        self.scale = torch.ones(width)
        self.gate = torch.ones(width)


def checkpoint(arm):
    return BASE / f"credit-{arm}.safetensors"


def outputs(part, arm):
    return BASE / f"view-{arm}-{part}.npz"


def train(arm, epochs=5, smoke=False, budget=6144):
    seed = 881
    start = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    idx = list(range(0, SPLITS["train"], BLOCK))
    if smoke:
        idx = idx[:1]
    # Accumulate moments without needing the full training cohort in RAM.
    count = 0
    center = second = 0
    for j in idx[:10]:
        x = read("train", j, arm)[0][::5].astype("d")
        count += len(x)
        center += x.sum(0)
        second += (x**2).sum(0)
    mean = center / count
    sd = np.sqrt(np.maximum(0, second / count - mean**2))
    net = Model(len(mean))
    net.center.copy_(torch.tensor(mean))
    net.scale.copy_(torch.tensor(1.0 / np.maximum(0.035, sd)))
    opt = torch.optim.AdamW(net.parameters(), lr=9e-4, weight_decay=0.012)
    stats = []
    for epoch in range(1, 1 + epochs):
        net.train()
        order = rng.permutation(idx)
        total = loss_sum = 0.0
        samples = steps = 0
        for k, j in enumerate(order):
            x, y, ptr, mask, _ = read("train", j, arm)
            progress = (epoch - 1 + k / len(order)) / epochs
            for group in opt.param_groups:
                group["lr"] = 8.5e-4 * (
                    0.15 + 0.85 * min(1.0, 0.15 + 30 * progress, (1 - progress) * 2)
                )
            for data, valid, _, aux in pieces(x, y, ptr, mask, rng, budget):
                target, w = aux
                opt.zero_grad(set_to_none=True)
                scores = net(data, valid)
                raw = F.binary_cross_entropy_with_logits(scores, target, reduction="none")
                value = w.sum()
                loss = (raw * w).sum() / value
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                samples += int(valid.sum())
                steps += 1
                total += float(value)
                loss_sum += loss.item() * float(value)
            del x
        stats.append(
            dict(
                model=arm,
                epoch=epoch,
                words=samples,
                batches=steps,
                loss=loss_sum / total,
                elapsed=time.perf_counter() - start,
                params=sum(p.numel() for p in net.parameters()),
                features=len(mean),
            )
        )
        print(arm, epoch, round(loss_sum / total, 6), round(stats[-1]["elapsed"], 2), flush=True)
        if not smoke:
            save_file(net.state_dict(), checkpoint(arm))
            write("first_fit_" + arm, stats)
    return net


@torch.inference_mode()
def predict(part, arm, budget=6144):
    weights = load_file(checkpoint(arm))
    net = Model(len(weights["center"]))
    net.load_state_dict(weights)
    net.eval()
    pred = []
    ptr = [0]
    elapsed = 0.0
    start = time.perf_counter()
    for j in range(0, SPLITS[part], BLOCK):
        x, y, p, mask, size = read(part, j, arm)
        begin = time.perf_counter()
        z = np.full((len(x), 2, 4), np.nan, "f")
        for data, valid, positions, _ in pieces(x, y, p, mask, None, budget):
            select = valid.numpy()
            z[positions[select]] = net(data, valid).sigmoid().numpy()[select]
        assert np.isfinite(z).all()
        z[:, :, 0] *= size
        z[:, :, 3] *= size
        pred.append(z)
        ptr.extend((ptr[-1] + p[1:]).tolist())
        elapsed += time.perf_counter() - begin
        del x
    assert len(ptr) == SPLITS[part] + 1
    result = dict(
        model=arm,
        part=part,
        rows=len(ptr) - 1,
        words=ptr[-1],
        network=elapsed,
        with_loading=time.perf_counter() - start,
    )
    np.savez(outputs(part, arm), pred=np.vstack(pred), ptr=np.array(ptr))
    write(f"first_credit_{arm}_{part}", [result])
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+", choices=tuple(ARMS))
    p.add_argument("--jobs", nargs="+", default=["train", "dev"], choices=tuple(SPLITS))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    for name in a.models:
        if a.smoke:
            train(name, 1, True)
        else:
            for job in a.jobs:
                if job == "train":
                    train(name)
                else:
                    predict(job, name)
