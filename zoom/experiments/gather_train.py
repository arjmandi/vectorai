"""Fit an independent question-token matcher using CPU and frozen ninth-layer features."""

import gc
import os
import resource
import sys
from hashlib import sha256
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from src.beacon import require
from src.data import CACHE, OUT
from src.gather_train import Projector, indices, match, partition, rotate
from src.velocity_store import check_seals

from .common import write

HERE = CACHE / "aperture"
FIT = ("fit", "spare", "extra", "stress")
SEED = 721649
BATCH = 40
PASSES = 4
WEIGHTS = OUT / "gather.safetensors"


class Frozen:
    def __init__(self, split):
        require(split in (*FIT, "tune"), "Not a training collection")
        with np.load(HERE / f"{split}_labels.npz") as f:
            self.truth = f["labels"]
        with np.load(CACHE / f"{split}-rank.npz") as f:
            self.ids = f["prior"][:, :8]
        with np.load(HERE / f"{split}_query.npz") as f:
            self.q, self.qp = torch.from_numpy(f["x"]), f["ptr"]
        with np.load(HERE / f"{split}_doc.npz") as f:
            self.d, self.dp = torch.from_numpy(f["x"]), f["ptr"]
        n = len(self.truth)
        require(
            n == len(self.qp) - 1 == len(self.ids)
            and self.ids.shape == (n, 8)
            and self.ids.min() >= 0
            and self.truth.min() >= 0
            and self.dp.size - 1 > max(self.ids.max(), self.truth.max()),
            "Invalid labels",
        )
        for a, p in ((self.q, self.qp), (self.d, self.dp)):
            require(
                p[0] == 0
                and a.shape == (p[-1], 384)
                and 0 < np.diff(p).min()
                and np.diff(p).max() <= 384
                and a.dtype == torch.float16,
                "Invalid states",
            )

    def selection(self, rows, address):
        iq, ok = indices(self.qp, rows)
        idoc, dok = indices(self.dp, address.ravel())
        return self.q[iq].float(), ok, self.d[idoc].float(), dok


def one(net, opt, rng, panel, turn, total, small):
    t0 = perf_counter()
    d = Frozen(panel)
    n = 256 if small else len(d.ids)
    samples = rotate(d.ids[:n], d.truth[:n], rng)
    batches = partition(np.diff(d.dp)[samples].max(1), rng, BATCH)
    net.train()
    loss = success = 0.0
    seen = 0
    for a, rows in enumerate(batches):
        rate = 0.0014 * (0.15 + 0.85 * (1 + np.cos(np.pi * (turn + a / len(batches)) / total)) / 2)
        for group in opt.param_groups:
            group["lr"] = rate
        opt.zero_grad(set_to_none=True)
        s = net(*d.selection(rows, samples[rows]))
        objective = F.cross_entropy(s, torch.zeros(len(rows), dtype=torch.long))
        objective.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        loss += float(objective.detach()) * len(rows)
        success += float((s.detach().argmax(1) == 0).sum())
        seen += len(rows)
        if a == 0 or (a + 1) % 100 == 0:
            print(
                "block",
                turn,
                panel,
                a + 1,
                len(batches),
                round(perf_counter() - t0, 2),
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                flush=True,
            )
    require(seen == n and np.isfinite(loss), "Lost training sample")
    return dict(
        split=panel,
        examples=n,
        batches=len(batches),
        loss=loss / n,
        accuracy=success / n,
        lr=rate,
        seconds=perf_counter() - t0,
    )


@torch.inference_mode()
def pilot(net, small=False):
    net.eval()
    d = Frozen("tune")
    n = 256 if small else 2048
    score = np.empty((n, 8))
    # Each document code is a function only of its own text.
    values = torch.cat([net.project(z.float(), False) for z in d.d.split(8192)])
    for a in range(0, n, 64):
        rows = np.arange(a, min(n, a + 64))
        iq, qok = indices(d.qp, rows)
        idoc, dok = indices(d.dp, d.ids[rows].ravel())
        u, g = net.project(d.q[iq].float(), True)
        s = match(u, g * qok, values[idoc], dok)
        score[rows] = s.numpy()
    require(np.isfinite(score).all(), "Nonfinite pilot result")
    ix = np.argsort(-score, axis=1, kind="stable")
    target = d.ids[:n] == d.truth[:n, None]
    counts = np.take_along_axis(target, ix, axis=1)
    return dict(
        probe=n,
        first=int(counts[:, 0].sum()),
        top3=int(counts[:, :3].sum()),
        initial=int(target[:, 0].sum()),
        ceiling=int(target.sum()),
    )


def train(small=False):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(SEED)
    net = Projector()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0014, weight_decay=0.01)
    start = perf_counter()
    best = -1
    trace = []
    evals = []
    turns = 0
    for p in range(1, 2 if small else PASSES + 1):
        for panel in FIT[:1] if small else FIT:
            rec = one(net, opt, rng, panel, turns, PASSES * len(FIT), small)
            trace.append(dict(epoch=p, **rec))
            turns += 1
            gc.collect()
        info = pilot(net, small)
        selected = info["first"] > best
        if selected:
            best = info["first"]
            if not small:
                file = WEIGHTS.with_suffix(".pending.safetensors")
                save_file(net.state_dict(), str(file))
                other = Projector()
                other.load_state_dict(load_file(str(file)))
                require(
                    all(torch.equal(t, other.state_dict()[k]) for k, t in net.state_dict().items()),
                    "Failed round trip",
                )
                os.replace(file, WEIGHTS)
        result = dict(
            epoch=p,
            **info,
            updated=int(selected),
            parameters=sum(t.numel() for t in net.parameters()),
            sha="pilot" if small else sha256(WEIGHTS.read_bytes()).hexdigest(),
            elapsed=perf_counter() - start,
        )
        print(result, flush=True)
        evals.append(result)
    if not small:
        write("gather_fit", trace)
        write("gather_select", evals)


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["pilot"]), "Usage: [pilot]")
    check_seals("GATHER-PLAN", "GATHER-FIT-CODE")
    train(bool(sys.argv[1:]))
