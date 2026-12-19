"""Frozen BGE, learned local conditional credit, private CPU training set only."""

import argparse
import csv
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from .literary_bert import CACHE, RESULTS

HOME = CACHE / "accounts" / "phrases"
SIZES = {"train": 3177, "dev": 454, "test": 908}
DIM = 76 + 64 + 141 + 384
LABELS = 4
SPLITS = {"local": 76, "direct": 140, "graph": 281}


class Credit(nn.Module):
    def __init__(self, width=72):
        super().__init__()
        self.register_buffer("center", torch.zeros(DIM))
        self.register_buffer("scale", torch.ones(DIM))
        self.register_buffer("gate", torch.ones(DIM))
        self.register_buffer(
            "bias0", torch.tensor([[-4.0, -4.0, -5.0, -2.8], [-1.9, -1.9, -2.5, -1.0]])
        )
        self.inp = nn.Linear(DIM, width)
        self.drop = nn.Dropout(0.16)
        self.steps = nn.ModuleList(
            nn.Conv1d(width, width, 3, padding=d, dilation=d) for d in [1, 2, 4, 8]
        )
        self.norm = nn.ModuleList(nn.LayerNorm(width) for _ in self.steps)
        self.final = nn.Linear(width, LABELS * 2)

    def forward(self, x, valid):
        raw = torch.clamp((x - self.center) * self.scale, -5.0, 5.0) * self.gate
        h = F.gelu(self.inp(self.drop(raw)))
        for norm, conv in zip(self.norm, self.steps, strict=True):
            z = (norm(h) * valid.unsqueeze(-1)).transpose(1, 2)
            v = conv(z).transpose(1, 2)
            h = h + self.drop(F.gelu(v))
        return self.final(h).view(x.shape[0], x.shape[1], 2, LABELS) + self.bias0


def load(part, j, mode="full"):
    with np.load(HOME / f"{part}-{j}.npz") as a, np.load(HOME / f"{mode}-{part}-{j}.npz") as b:
        ptr = a["ptr"]
        assert np.array_equal(ptr, b["ptr"])
        x = np.column_stack([b["x"], a["head"], b["graph"], a["state"]])
        mask = b["has"]
        y = b["y"].astype("f")
    if part == "train":
        size = np.maximum(1.0, x[:, 37:38].astype("f"))
        y[:, :, 0] /= size
        y[:, :, 3] /= size
        assert np.all(y >= 0) and np.all(y <= 1.0001)
    return x, y, ptr, mask


def pieces(x, y, ptr, mask, rng=None, budget=6144):
    size = np.diff(ptr)
    ids = np.arange(len(size))
    if rng is not None:
        ids = ids[mask.any(1)]
        order = ids[np.argsort(size[ids] * rng.uniform(0.94, 1.06, len(ids)))]
    else:
        order = ids[np.argsort(size[ids])]
    batches = []
    a = 0
    for b in range(1, len(order)):
        if (b - a + 1) * size[order[b]] > budget:
            batches.append(order[a:b])
            a = b
    if len(order):
        batches.append(order[a:])
    if rng is not None:
        rng.shuffle(batches)
    for take in batches:
        width = int(size[take].max())
        col = np.arange(width)
        positions = ptr[take, None] + col
        valid = col < size[take, None]
        indices = np.where(valid, positions, 0)
        data = torch.from_numpy(x[indices].astype("f"))
        params = (torch.from_numpy(valid), positions)
        if rng is not None:
            v = torch.from_numpy(y[indices])
            weight = np.broadcast_to(mask[take, None, :, None], v.shape)
            weight = weight * valid[:, :, None, None]
            weight = weight * np.clip(np.sqrt(500.0 / size[take]), 0.3, 1.8)[:, None, None, None]
            weight *= np.array([3.0, 1.0])[None, None, :, None]
            weight *= np.array([1.0, 1.0, 0.75, 0.4])
            aux = (v, torch.from_numpy(weight.astype("f")))
        else:
            aux = None
        yield data, *params, aux


def train(kind, epochs, budget, seed, only=0):
    torch.manual_seed(seed)
    net = Credit()
    rng = np.random.default_rng(seed)
    idx = list(range(0, SIZES["train"], 64))
    if only:
        idx = idx[:only]
    sample = []
    for j in idx[:10]:
        x, _, _, _ = load("train", j)
        sample.append(x[::5].astype("f"))
    a = np.concatenate(sample)
    net.center.copy_(torch.from_numpy(a.mean(0)))
    net.scale.copy_(torch.from_numpy(1.0 / np.maximum(0.035, a.std(0))))
    net.gate[SPLITS[kind] : 281] = 0.0
    if kind == "local":
        net.gate[281:] = 0.0
    opt = torch.optim.AdamW(net.parameters(), lr=9.0e-4, weight_decay=0.012)
    logs = []
    start = time.perf_counter()
    for epoch in range(epochs):
        net.train()
        order = rng.permutation(idx)
        loss_sum = 0.0
        amount = steps = seen = 0
        for k, j in enumerate(order):
            x, y, ptr, mask = load("train", j)
            progress = (epoch + k / len(order)) / epochs
            for group in opt.param_groups:
                group["lr"] = 0.00085 * (
                    0.15 + 0.85 * min(1.0, 0.15 + 30 * progress, (1.0 - progress) * 2.0)
                )
            for data, valid, _, aux in pieces(x, y, ptr, mask, rng, budget):
                target, w = aux
                opt.zero_grad(set_to_none=True)
                scores = net(data, valid)
                raw = F.binary_cross_entropy_with_logits(scores, target, reduction="none")
                total = w.sum()
                loss = (raw * w).sum() / total
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                seen += int(valid.sum())
                steps += 1
                amount += float(total)
                loss_sum += loss.item() * float(total)
            if (k + 1) % 10 == 0 or k == len(order) - 1:
                print(
                    kind,
                    epoch,
                    k + 1,
                    steps,
                    seen,
                    round(loss_sum / amount, 6),
                    round(time.perf_counter() - start, 1),
                    flush=True,
                )
        logs.append(
            dict(
                model=kind,
                epoch=epoch + 1,
                words=seen,
                steps=steps,
                loss=loss_sum / amount,
                elapsed=time.perf_counter() - start,
                params=sum(p.numel() for p in net.parameters()),
                features=int(net.gate.sum().item()),
            )
        )
        assert np.isfinite(logs[-1]["loss"])
        if not only:
            save_file(net.state_dict(), HOME / f"word-{kind}.safetensors")
    if not only:
        with (RESULTS / f"phrase_train_{kind}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=logs[0].keys())
            writer.writeheader()
            writer.writerows(logs)


@torch.inference_mode()
def predict(part, kind, mode, budget=6144):
    net = Credit()
    net.load_state_dict(load_file(HOME / f"word-{kind}.safetensors"))
    net.eval()
    out = []
    ptr = [0]
    start = time.perf_counter()
    for j in range(0, SIZES[part], 64):
        x, y, q, mask = load(part, j, mode)
        logits = np.full((len(x), 2, LABELS), np.nan, "f")
        for data, valid, positions, _ in pieces(x, y, q, mask, None, budget):
            select = valid.numpy()
            logits[positions[select]] = net(data, valid).sigmoid().numpy()[select]
        assert np.isfinite(logits).all()
        size = np.maximum(1.0, x[:, 37:38].astype("f"))
        logits[:, :, 0] *= size
        logits[:, :, 3] *= size
        out.append(logits)
        ptr.extend((ptr[-1] + q[1:]).tolist())
    yhat = np.vstack(out)
    np.savez_compressed(HOME / f"output-{kind}-{mode}-{part}.npz", pred=yhat, ptr=np.array(ptr))
    info = dict(
        model=kind,
        evaluation=part,
        mode=mode,
        n=len(ptr) - 1,
        words=len(yhat),
        elapsed=time.perf_counter() - start,
    )
    with (RESULTS / f"phrase_predict_{kind}_{mode}_{part}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=info.keys())
        writer.writeheader()
        writer.writerow(info)
    print(info, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("jobs", nargs="+", choices=["train", "dev", "test"])
    p.add_argument(
        "--models", nargs="+", default=["local", "direct", "graph"], choices=list(SPLITS)
    )
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--budget", type=int, default=6144)
    p.add_argument("--only", type=int, default=0)
    p.add_argument("--seed", type=int, default=881)
    p.add_argument("--mode", choices=["full", "shuffle", "step"], default="full")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    for kind in a.models:
        for task in a.jobs:
            if task == "train":
                train(kind, a.epochs, a.budget, a.seed, a.only)
            else:
                predict(task, kind, a.mode, a.budget)
