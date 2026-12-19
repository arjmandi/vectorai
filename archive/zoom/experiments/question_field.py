"""Learn a low-rank query-conditioned gradient field on a passage's cached states."""

import argparse
import csv
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from .aperture_head import FIT, HOME, OUT, RESULTS, Locator, Pairs, decide, loss

ALPHA = 0.75


def transition(scores, qmask, dmask):
    """Row and column conditionals of the same positive bipartite weights."""
    c = scores.masked_fill(~qmask[:, None, :], -torch.inf).softmax(-1)
    d = scores.transpose(1, 2).masked_fill(~dmask[:, None, :], -torch.inf).softmax(-1)
    return c * dmask[:, :, None], d * qmask[:, :, None]


def smooth(c, d, x, alpha=ALPHA, steps=None):
    """Return P Z, P = C D, Z = (1-alpha) X + alpha P Z."""
    if not 0 <= alpha < 1 or (steps is not None and steps < 0):
        raise ValueError("Invalid response coefficients")
    v = d @ x
    if alpha == 0 or steps == 0:
        return c @ v
    k = d @ c
    inp = (1 - alpha) * v
    if steps is None:
        eye = torch.eye(k.size(1), dtype=k.dtype, device=k.device)
        value = torch.linalg.solve(eye - alpha * k, inp)
    else:
        value = v
        for _ in range(steps):
            value = inp + alpha * (k @ value)
    return c @ value


class Field(Locator):
    def __init__(self, mode="flow", alpha=ALPHA, steps=None):
        super().__init__()
        self.mode = mode
        self.alpha = alpha if mode == "flow" else 0.0
        self.refinements = steps
        self.rev = nn.Linear(40, 33)
        self.dialogue = nn.Linear(40 * 3 + 32 * 2, 64)
        self.merge = nn.Linear(64, 40)
        # Start near the fitted local score. Preserve the same parameterization
        # and initialization for both feedback experiments.
        nn.init.normal_(self.merge.weight, 0, 0.005)
        nn.init.zeros_(self.merge.bias)

    def response(self, h, raw, values, aligned, request, mask, ok):
        x = F.layer_norm(h, (40,))
        z = self.rev(self.drop(x))
        score = raw + (z[:, :, :32] @ values.transpose(1, 2)) * (0.5 / (32**0.5)) + z[:, :, 32:]
        c, d = transition(score, mask, ok)
        y = smooth(c, d, x, self.alpha, self.refinements)
        z = self.dialogue(torch.cat([x, y, x * y, aligned, aligned * request[:, None]], dim=-1))
        return h + self.merge(self.drop(F.gelu(z)))

    def forward(self, q, word, mask, ref, d, name, ok):
        if self.mode == "local":
            return super().forward(q, word, mask, ref, d, name, ok)
        q = self.normalize(q)
        d = self.normalize(d)
        q0 = (q * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)
        request = self.request(torch.cat([q[:, 0], q0, self.normalize(ref)], dim=-1))
        keys = self.question(self.drop(q))
        values = self.focus(q)
        proj = self.doc(self.drop(d))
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
        h = F.gelu(
            self.mix(torch.cat([local, local * request[:, None], local * aligned, extra], dim=-1))
        )
        for j, conv in enumerate(self.steps):
            v = self.drop(h) * ok[:, :, None]
            h = h + 0.5 * F.gelu(conv(v.transpose(1, 2)).transpose(1, 2))
            if j == 1:
                h = self.response(h, affinity, values, aligned, request, mask, ok)
        return self.output(h).masked_fill(~ok[:, :, None], -1.0e4)


def name(mode):
    return "q" + mode


def weightfile(mode, smoke=False):
    return (HOME if smoke else OUT) / ("aperture-" + name(mode) + ".safetensors")


def fit(mode, epochs, batch, smoke=False):
    torch.manual_seed(46037)
    rng = np.random.default_rng(3492)
    net = Field(mode)
    args = load_file(str(OUT / "aperture-main.safetensors"))
    diff = net.load_state_dict(args, strict=False)
    assert not diff.unexpected_keys and len(diff.missing_keys) == 6
    base = [v for k, v in net.named_parameters() if k in args]
    added = [v for k, v in net.named_parameters() if k not in args]
    opt = torch.optim.AdamW([dict(params=base), dict(params=added)], lr=0.00043, weight_decay=0.025)
    valid = Pairs("tune").labels()
    mix = [Pairs(k).labels() for k in (("fit",) if smoke else FIT)]
    valid_rows = valid.train(np.random.default_rng(77), neg=0.4, limit=96 if smoke else 2048)
    valid_rows = valid_rows[np.argsort(valid.d.length[valid_rows[:, 1]])]
    best = np.inf
    lines = []
    clock = time.perf_counter()
    for epoch in range(epochs):
        jobs = []
        for panel in mix:
            rows = panel.train(rng, 0.45, limit=620 if smoke else None)
            width = panel.d.length[rows[:, 1]] + rng.normal(size=len(rows)) * 7
            order = np.argsort(width)
            for i in range(0, len(order), batch):
                jobs.append((panel, rows[order[i : i + batch]]))
        rng.shuffle(jobs)
        net.train()
        train = []
        for j, (parts, z) in enumerate(jobs):
            opt.zero_grad(set_to_none=True)
            out = net(*parts.batch(z))
            val = loss(out, torch.from_numpy(z[:, 2:].copy()).long())
            val.backward()
            norm = nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            if not np.isfinite(float(norm)):
                raise ArithmeticError("Nonfinite gradient")
            p = (epoch + j / len(jobs)) / epochs
            for param, t in zip(opt.param_groups, [0.00048, 0.0025], strict=True):
                param["lr"] = t * (1.0 - 0.88 * p) * min(1.0, (epoch * len(jobs) + j + 1) / 25)
            opt.step()
            train.append(float(val.detach()))
            if j % 150 == 0:
                print(
                    mode,
                    epoch,
                    j,
                    len(jobs),
                    round(np.mean(train[-120:]), 4),
                    round(time.perf_counter() - clock, 2),
                    flush=True,
                )
        net.eval()
        total = 0.0
        center = 0
        count = 0
        with torch.inference_mode():
            for j in range(0, len(valid_rows), batch):
                r = valid_rows[j : j + batch]
                out = net(*valid.batch(r))
                target = torch.from_numpy(r[:, 2:].copy()).long()
                total += float(loss(out, target)) * len(r)
                _, mass = decide(out)
                mid = mass.argmax(1) + 1
                center += int(((mid >= target[:, 0]) & (mid <= target[:, 1])).sum())
                count += int((target[:, 0] > 0).sum())
        selected = total < best
        if selected:
            best = total
            save_file(net.state_dict(), str(weightfile(mode, smoke)))
        lines.append(
            dict(
                epoch=epoch,
                fit=sum(len(x) for _, x in jobs),
                train=np.mean(train),
                validation=len(valid_rows),
                objective=total / len(valid_rows),
                center=center / count,
                selected=int(selected),
                elapsed=time.perf_counter() - clock,
            )
        )
        print(lines[-1], flush=True)
        with open(
            (HOME if smoke else RESULTS) / f"question_train_{mode}.csv", "w", newline=""
        ) as stream:
            w = csv.DictWriter(stream, fieldnames=lines[0].keys())
            w.writeheader()
            w.writerows(lines)


@torch.inference_mode()
def forecast(mode, split, batch=80, steps=None):
    tag = name(mode) + ("" if steps is None else "_s" + str(steps))
    net = Field(mode, steps=steps)
    net.load_state_dict(load_file(str(weightfile(mode))))
    net.eval()
    p = Pairs(split)
    d = p.ids.ravel()
    q = np.repeat(np.arange(len(p.ids)), p.ids.shape[1])
    order = np.argsort(p.d.length[d], kind="stable")
    ptr = np.r_[0, np.cumsum(p.d.length[d])]
    mass = np.empty(ptr[-1], "f")
    logit = np.empty((ptr[-1], 3), "f2")
    evidence = np.empty(len(d), "f")
    tick = time.perf_counter()
    for i in range(0, len(order), batch):
        take = order[i : i + batch]
        raw = net(*p.batch(np.column_stack([q[take], d[take]])))
        value, distribution = decide(raw)
        evidence[take] = value.numpy()
        dist = distribution.numpy()
        for j, k in enumerate(take):
            mass[ptr[k] : ptr[k + 1]] = dist[j, : ptr[k + 1] - ptr[k]]
            logit[ptr[k] : ptr[k + 1]] = raw[j, : ptr[k + 1] - ptr[k]].numpy()
        if i % (batch * 256) == 0:
            print(split, tag, i, len(order), round(time.perf_counter() - tick, 2), flush=True)
    elapsed = time.perf_counter() - tick
    assert np.isfinite(logit).all()
    np.savez(
        HOME / f"{split}_posterior_{tag}.npz",
        mass=mass,
        logit=logit,
        ptr=ptr,
        evidence=evidence.reshape(p.ids.shape),
        seconds=elapsed,
        ids=p.ids,
    )
    print(split, tag, len(q), round(elapsed, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["flow", "once", "local"])
    p.add_argument("jobs", nargs="+", choices=["smoke", "fit", "tune", "check", "test", "adv"])
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch", type=int, default=72)
    p.add_argument("--steps", type=int)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    for job in a.jobs:
        if job == "smoke":
            fit(a.mode, 1, a.batch, True)
        elif job == "fit":
            fit(a.mode, a.epochs, a.batch)
        else:
            forecast(a.mode, job, a.batch, a.steps)
