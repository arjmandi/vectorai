"""Train compact span predictors on the full reader's response and the hard boundaries."""

import argparse
import csv
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from .aperture_head import FIT, HOME, OUT, RESULTS, Pairs, decide, loss
from .question_field import Field


class Examples(Pairs):
    def __init__(self, split):
        super().__init__(split)
        self.labels()
        with np.load(HOME / f"{split}_teacher.npz") as f:
            self.teacher = torch.from_numpy(f["logit"])
            self.ptr = f["ptr"]
            self.limit = np.diff(self.ptr)
            self.rows = f["q"]
            self.cols = f["doc"]
        n = len(self.truth)
        assert np.array_equal(self.rows, np.arange(n).repeat(2))
        assert np.array_equal(self.cols[::2], self.truth)
        assert (self.limit <= 1 + self.d.length[self.cols]).all()

    def targets(self, rows, width):
        q, doc = rows[:, :2].T
        code = 2 * q + (self.truth[q] != doc)
        assert np.array_equal(doc, self.cols[code])
        col = np.arange(width + 1)
        valid = col < self.limit[code, None]
        index = self.ptr[code, None] + np.where(valid, col, 0)
        return self.teacher[torch.from_numpy(index)].float(), torch.from_numpy(valid)


def objective(output, expected, soft, visible, temperature=2.0, ratio=0.5):
    """Distill two probability distributions over null and untruncated source positions."""
    hard = loss(output, expected)
    student = F.pad(output[:, :, :2], (0, 0, 1, 0))
    if soft.shape != student.shape or not visible[:, 0].all():
        raise ValueError("Check teacher columns")
    target = F.softmax((soft / temperature).masked_fill(~visible[:, :, None], -1e4), dim=1)
    logits = (student / temperature).masked_fill(~visible[:, :, None], -1e4)
    cross = F.kl_div(F.log_softmax(logits, dim=1), target, reduction="batchmean") * 0.5
    return (1 - ratio) * hard + (ratio * temperature**2) * cross


def file(mode, smoke=False):
    return (HOME if smoke else OUT) / f"aperture-d{mode}.safetensors"


def train(mode, epochs=5, batch=72, smoke=False):
    torch.manual_seed(46037)
    rng = np.random.default_rng(3492)
    net = Field(mode)
    warm = load_file(str(OUT / "aperture-main.safetensors"))
    diff = net.load_state_dict(warm, strict=False)
    assert not diff.unexpected_keys and len(diff.missing_keys) == 6
    groups = [
        dict(params=[v for k, v in net.named_parameters() if (k in warm) == old])
        for old in [True, False]
    ]
    opt = torch.optim.AdamW(groups, lr=0.00043, weight_decay=0.025)
    valid = Pairs("tune").labels()
    pool = [Examples(k) for k in (("fit",) if smoke else FIT)]
    trials = valid.train(np.random.default_rng(77), neg=0.4, limit=96 if smoke else 2048)
    trials = trials[np.argsort(valid.d.length[trials[:, 1]])]
    best = np.inf
    records = []
    start = time.perf_counter()
    for epoch in range(epochs):
        jobs = []
        for panel in pool:
            z = panel.train(rng, 0.45, limit=620 if smoke else None)
            width = panel.d.length[z[:, 1]] + rng.normal(size=len(z)) * 7
            order = np.argsort(width)
            for i in range(0, len(order), batch):
                jobs.append((panel, z[order[i : i + batch]]))
        rng.shuffle(jobs)
        net.train()
        train = []
        for j, (p, rows) in enumerate(jobs):
            opt.zero_grad(set_to_none=True)
            estimate = net(*p.batch(rows))
            teacher, visible = p.targets(rows, estimate.shape[1])
            val = objective(estimate, torch.from_numpy(rows[:, 2:].copy()).long(), teacher, visible)
            val.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            if not np.isfinite(float(norm)):
                raise ArithmeticError("Nonfinite gradient")
            frac = (epoch + j / len(jobs)) / epochs
            for group, t in zip(opt.param_groups, [0.00048, 0.0025], strict=True):
                group["lr"] = t * (1.0 - 0.88 * frac) * min(1.0, (epoch * len(jobs) + j + 1) / 25)
            opt.step()
            train.append(float(val.detach()))
            if j % 150 == 0:
                print(
                    mode,
                    epoch,
                    j,
                    len(jobs),
                    round(np.mean(train[-120:]), 4),
                    round(time.perf_counter() - start, 1),
                    flush=True,
                )
        net.eval()
        total = 0.0
        center = count = 0
        with torch.inference_mode():
            for j in range(0, len(trials), batch):
                x = trials[j : j + batch]
                pred = net(*valid.batch(x))
                span = torch.from_numpy(x[:, 2:].copy()).long()
                total += float(loss(pred, span)) * len(x)
                _, mass = decide(pred)
                mid = mass.argmax(1) + 1
                center += int(((mid >= span[:, 0]) & (mid <= span[:, 1])).sum())
                count += int((span[:, 0] > 0).sum())
        improved = total < best
        if improved:
            best = total
            save_file(net.state_dict(), str(file(mode, smoke)))
        records.append(
            dict(
                epoch=epoch,
                fit=sum(len(x) for _, x in jobs),
                train=np.mean(train),
                validation=len(trials),
                objective=total / len(trials),
                center=center / count,
                selected=int(improved),
                elapsed=time.perf_counter() - start,
            )
        )
        print(records[-1], flush=True)
        with open((HOME if smoke else RESULTS) / f"distill_{mode}.csv", "w", newline="") as out:
            w = csv.DictWriter(out, fieldnames=records[0].keys())
            w.writeheader()
            w.writerows(records)


@torch.inference_mode()
def forecast(mode, split, batch):
    net = Field(mode)
    net.load_state_dict(load_file(str(file(mode))))
    net.eval()
    p = Pairs(split)
    d = p.ids.ravel()
    length = p.d.length[d]
    ptr = np.r_[0, np.cumsum(length)]
    order = np.argsort(length, kind="stable")
    mass = np.empty(ptr[-1], "f")
    logit = np.empty((ptr[-1], 3), "f2")
    evidence = np.empty(len(d), "f")
    tick = time.perf_counter()
    for i in range(0, len(order), batch):
        take = order[i : i + batch]
        raw = net(*p.batch(np.column_stack([take // p.ids.shape[1], d[take]])))
        value, distribution = decide(raw)
        evidence[take] = value.numpy()
        col = np.arange(raw.shape[1])
        valid = col[None, :] < length[take, None]
        ix = (ptr[take, None] + col[None, :])[valid]
        mass[ix] = distribution.numpy()[valid]
        logit[ix] = raw.numpy()[valid]
        if i % (batch * 256) == 0:
            print(split, mode, i, len(d), round(time.perf_counter() - tick, 2), flush=True)
    elapsed = time.perf_counter() - tick
    assert np.isfinite(logit).all()
    np.savez(
        HOME / f"{split}_posterior_d{mode}.npz",
        mass=mass,
        logit=logit,
        ptr=ptr,
        evidence=evidence.reshape(p.ids.shape),
        seconds=elapsed,
        ids=p.ids,
    )
    print(split, mode, len(d), round(elapsed, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["flow", "once", "local"])
    p.add_argument("jobs", nargs="+", choices=["smoke", "fit", "tune", "check", "test", "adv"])
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch", type=int, default=72)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    for job in a.jobs:
        if job in ("fit", "smoke"):
            train(a.mode, 1 if job == "smoke" else a.epochs, a.batch, job == "smoke")
        else:
            forecast(a.mode, job, a.batch)
