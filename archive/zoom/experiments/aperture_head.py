"""A small reusable question-to-token location head trained in the CPU reference environment."""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "tmp"
OUT = ROOT / "output"
RESULTS = ROOT / "results"
HOME = CACHE / "aperture"
FIT = ("fit", "spare", "extra", "stress")


class Bank:
    def __init__(self, name):
        with np.load(HOME / f"{name}.npz") as f:
            self.data = torch.from_numpy(f["x"])
            self.ref = torch.from_numpy(f["cls"])
            self.ptr = f["ptr"]
            self.length = np.diff(self.ptr)
            self.ids = torch.from_numpy(f["ids"])
            self.slots = f["slots"]

    def batch(self, rows):
        width = int(self.length[rows].max())
        left = np.arange(width)
        mask = left < self.length[rows, None]
        ind = torch.from_numpy(self.ptr[rows, None] + np.where(mask, left, 0))
        return self.data[ind].float(), self.ids[ind], torch.from_numpy(mask), self.ref[rows].float()


class Pairs:
    def __init__(self, split):
        self.split = split
        self.q = Bank(split + "_query")
        self.d = Bank(split + "_doc")
        with np.load(CACHE / f"{split}-rank.npz") as f:
            self.ids = f["prior"][:, :8]
            self.prior = f["b"][:, :8]
        assert len(self.ids) == len(self.q.length)

    def labels(self):
        with np.load(HOME / f"{self.split}_labels.npz") as f:
            self.truth = f["labels"]
            allrefs = f["bounds"]
        answer = np.full((*allrefs.shape[:2], 2), -1, dtype="i")
        for i, j in enumerate(self.truth):
            spans = self.d.slots[self.d.ptr[j] : self.d.ptr[j + 1]]
            for idx, (left, right) in enumerate(allrefs[i]):
                if left < 0:
                    continue
                q = np.flatnonzero((spans[:, 0] < right) & (spans[:, 1] > left))
                if len(q) and spans[q[0], 0] <= left and spans[q[-1], 1] >= right:
                    answer[i, idx] = q[[0, -1]]
        self.gold = answer
        return self

    def train(self, rng, neg=0.5, limit=None):
        idx = np.flatnonzero(self.gold[:, 0, 0] >= 0)
        if limit:
            idx = idx[:limit]
        pos = self.truth[idx]
        y = self.gold[idx, 0] + 1
        swap = (pos == self.ids[idx, 0]).astype(int)
        hard = self.ids[idx, swap]
        assert not np.any(hard == pos)
        sel = rng.random(len(idx)) < neg
        return np.vstack(
            [
                np.column_stack([idx, pos, y]),
                np.column_stack([idx[sel], hard[sel], np.zeros((sel.sum(), 2), int)]),
            ]
        )

    def batch(self, index):
        req, doc = index[:, :2].T
        q, word, mask, ref = self.q.batch(req)
        d, name, ok, _ = self.d.batch(doc)
        return q, word, mask, ref, d, name, ok


class Locator(nn.Module):
    """Project token states once. Four local updates combine matched and nearby tokens."""

    def __init__(self):
        super().__init__()
        self.doc = nn.Linear(384, 96)
        self.question = nn.Linear(384, 64)
        self.focus = nn.Linear(384, 32)
        self.request = nn.Linear(384 * 3, 32)
        self.mix = nn.Linear(32 * 3 + 4, 40)
        self.steps = nn.ModuleList(
            nn.Conv1d(40, 40, 5, dilation=d, padding=2 * d) for d in (1, 2, 4, 8)
        )
        self.output = nn.Linear(40, 3)
        self.drop = nn.Dropout(0.12)

    def normalize(self, x):
        return F.layer_norm(x, (384,))

    def forward(self, q, word, mask, ref, d, name, ok):
        q = self.normalize(q)
        d = self.normalize(d)
        q0 = (q * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)
        request = self.request(torch.cat([q[:, 0], q0, self.normalize(ref)], dim=-1))
        keys = self.question(self.drop(q))
        values = self.focus(q)
        proj = self.doc(self.drop(d))
        # During training the code receives quantization-scale perturbations.
        if self.training:
            proj = proj + 0.008 * torch.randn_like(proj)
        raw, local = proj.split([64, 32], dim=-1)
        affinity = (raw @ keys.transpose(1, 2)) * 0.125
        same = (name[:, :, None] == word[:, None, :]) & mask[:, None, :]
        affinity = affinity.masked_fill(~mask[:, None, :], -1.0e4)
        weight = affinity.softmax(2)
        aligned = weight @ values
        extra = torch.stack(
            [affinity.amax(2), weight.amax(2), same.float().sum(2), (weight * same).sum(2)], dim=-1
        )
        hidden = F.gelu(
            self.mix(torch.cat([local, local * request[:, None], local * aligned, extra], dim=-1))
        )
        for conv in self.steps:
            value = self.drop(hidden) * ok[:, :, None]
            hidden = hidden + 0.5 * F.gelu(conv(value.transpose(1, 2)).transpose(1, 2))
        return self.output(hidden).masked_fill(~ok[:, :, None], -1.0e4)


def loss(logit, spans):
    # The null location has zero logit for each of start, end and anchor center.
    with_null = F.pad(logit, (0, 0, 1, 0))
    y = torch.cat([spans, spans.sum(1, keepdim=True) // 2], dim=1)
    return F.cross_entropy(with_null, y)


def decide(logit):
    score = torch.logsumexp(logit, dim=1).mean(1)
    z = (logit.softmax(1) * torch.tensor([0.25, 0.25, 0.5])).sum(2)
    return score, z


def locations(p, width):
    # Equivalent to a hard max-mass window with no token-partition constraints.
    if len(p) < width:
        return 0
    z = np.r_[0.0, np.cumsum(p, dtype="d")]
    return int(np.argmax(z[width:] - z[:-width]))


@torch.inference_mode()
def pilot(net, panel, k=2048):
    net.eval()
    ids = panel.truth[:k]
    order = np.argsort(panel.d.length[ids], kind="stable")
    rows = []
    for base in range(0, len(ids), 80):
        q = order[base : base + 80]
        pred = net(*panel.batch(np.column_stack([q, ids[q]])))
        _, mass = decide(pred)
        for i, j in enumerate(q):
            a, b = panel.gold[j, 0]
            m = mass[i, : panel.d.length[ids[j]]].numpy()
            rows.append(
                [
                    a <= m.argmax() <= b,
                    *[o <= a and b < o + w for w in [32, 48, 64, 96] for o in [locations(m, w)]],
                ]
            )
    return np.mean(rows, 0)


def train(parts, epochs, batch, tag, limit=None):
    rng = np.random.default_rng(12641)
    torch.manual_seed(1773)
    t0 = time.perf_counter()
    records = [Pairs(s).labels() for s in parts]
    valid = Pairs("tune").labels()
    print("loaded", parts, [len(x.ids) for x in records], time.perf_counter() - t0, flush=True)
    net = Locator()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0017, weight_decay=0.025)
    best = -np.inf
    log = []
    total = 0
    for epoch in range(epochs):
        net.train()
        tasks = []
        costs = []
        for panel in records:
            data = panel.train(rng, 0.45, limit)
            noisy = panel.d.length[data[:, 1]] + rng.normal(size=len(data)) * 12
            order = np.argsort(noisy)
            for i in range(0, len(order), batch):
                tasks.append((panel, data[order[i : i + batch]]))
        rng.shuffle(tasks)
        for step, (panel, row) in enumerate(tasks):
            opt.zero_grad(set_to_none=True)
            out = net(*panel.batch(row))
            value = loss(out, torch.from_numpy(row[:, 2:].copy()).long())
            value.backward()
            norm = nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            total += 1
            for group in opt.param_groups:
                group["lr"] = (
                    0.0016
                    * min(1.0, total / 50.0)
                    * (1.0 - 0.88 * (epoch + step / len(tasks)) / epochs)
                )
            opt.step()
            costs.append(float(value.detach()))
            if not np.isfinite(float(norm)):
                raise ArithmeticError("Nonfinite gradient")
            if step % 200 == 0:
                print(
                    tag,
                    epoch,
                    step,
                    len(tasks),
                    round(float(np.mean(costs[-100:])), 4),
                    round(time.perf_counter() - t0, 2),
                    flush=True,
                )
        acc = pilot(net, valid, 256 if limit else 2048)
        objective = acc[1:].mean()
        improved = objective > best
        if improved:
            best = objective
            save_file(
                net.state_dict(), str((HOME if limit else OUT) / f"aperture-{tag}.safetensors")
            )
        log.append(
            dict(
                epoch=epoch,
                steps=total,
                loss=np.mean(costs),
                center=acc[0],
                w32=acc[1],
                w48=acc[2],
                w64=acc[3],
                w96=acc[4],
                selected=int(improved),
                elapsed=time.perf_counter() - t0,
            )
        )
        print(log[-1], flush=True)
        if not limit:
            with open(RESULTS / f"aperture_train_{tag}.csv", "w", newline="") as stream:
                w = csv.DictWriter(stream, fieldnames=log[0].keys())
                w.writeheader()
                w.writerows(log)


@torch.inference_mode()
def forecast(split, tag, batch=96):
    net = Locator()
    net.load_state_dict(load_file(str(OUT / f"aperture-{tag}.safetensors")))
    net.eval()
    p = Pairs(split)
    d = p.ids.ravel()
    q = np.repeat(np.arange(len(p.ids)), p.ids.shape[1])
    order = np.argsort(p.d.length[d], kind="stable")
    ptr = np.r_[0, np.cumsum(p.d.length[d])]
    mass = np.empty(ptr[-1], "f")
    logit = np.empty((ptr[-1], 3), "f2")
    evidence = np.empty(len(d), "f")
    pos = np.empty((len(d), 2), "i")
    tick = time.perf_counter()
    for i in range(0, len(order), batch):
        take = order[i : i + batch]
        raw = net(*p.batch(np.column_stack([q[take], d[take]])))
        value, distribution = decide(raw)
        evidence[take] = value.numpy()
        dist = distribution.numpy()
        pos[take] = raw[:, :, :2].argmax(1).numpy()
        for j, k in enumerate(take):
            mass[ptr[k] : ptr[k + 1]] = dist[j, : ptr[k + 1] - ptr[k]]
            logit[ptr[k] : ptr[k + 1]] = raw[j, : ptr[k + 1] - ptr[k]].numpy()
    elapsed = time.perf_counter() - tick
    print(split, tag, len(q), elapsed, flush=True)
    np.savez(
        HOME / f"{split}_posterior_{tag}.npz",
        mass=mass,
        logit=logit,
        ptr=ptr,
        evidence=evidence.reshape(p.ids.shape),
        pos=pos.reshape((*p.ids.shape, 2)),
        seconds=elapsed,
        ids=p.ids,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--batch", type=int, default=80)
    p.add_argument("--tag", default="main")
    p.add_argument("jobs", nargs="+")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    for task in a.jobs:
        if task == "smoke":
            train(["fit"], 2, a.batch, a.tag, 1024)
        elif task == "fit":
            train(FIT, a.epochs, a.batch, a.tag)
        else:
            forecast(task, a.tag)
