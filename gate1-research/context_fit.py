"""Shared law and direct competitors. Fits never receive test states."""

import json
import resource

import numpy as np
import torch
from context_code import METHODS, predict, width
from factor_lab import ROOT, clock, heads

from budget import cap_for
from common import digest, save_json, verify
from hidden import trajectory_path
from machine import attributes
from static import assign, kmeans

PUBLIC = ROOT / "tmp" / "context"
TRACES = ROOT / "calibration"


def signal(y, h, mode):
    if mode == 0:
        return y
    f = attributes.infer(y, h)[0]
    return np.column_stack(
        [y] + [np.eye(k + 1)[c + 1] for c, k in zip(f.T, attributes.WIDTHS, strict=True)]
    )


def build(y, h, mode, k):
    x = signal(y, h, mode)
    options = []
    for seed in range(8):
        c, n, ids = kmeans(x, k, seed + 276)
        options.append((np.sum((x - c[ids]) ** 2), c))
    return min(options, key=lambda o: o[0])[1].astype("<f4")


def model_path(task, mode, m):
    return PUBLIC / f"{task}-{mode}-{m}.npz"


def initialize(method):
    params = {}

    def param(shape, std):
        return torch.nn.Parameter(torch.randn(shape) * std)

    point = method == "point"
    for i in range(4 if method == "stack" else 1):
        a = str(i) + "_"
        if not point:
            params[a + "att"] = param((24, 16), 0.25)
        d = 48 if point else 120
        params[a + "a"] = param((d, 64), 1 / np.sqrt(d))
        params[a + "b"] = param((64,), 0.03)
        params[a + "c"] = param((64, 24), 0.012)
        params[a + "d"] = param((24,), 0)
    return params


def forward(z, p, method):
    def f(u, i=0):
        a = str(i) + "_"
        if method == "point":
            x = torch.cat((u, z), dim=-1)
        else:
            left = torch.cat((torch.zeros_like(u[:, :1]), u[:, :-1]), dim=1)
            right = torch.cat((u[:, 1:], torch.zeros_like(u[:, :1])), dim=1)
            q, k = (u @ p[a + "att"]).chunk(2, dim=-1)
            context = q.softmax(-1) @ (k.softmax(1).transpose(1, 2) @ u)
            x = torch.cat((u, z, left, right, context), dim=-1)
        return torch.tanh(x @ p[a + "a"] + p[a + "b"]) @ p[a + "c"] + p[a + "d"] - 0.4 * (u - z)

    if method in ("one", "point"):
        return z + f(z)
    u = z
    if method in ("tied", "stack"):
        for i in range(4):
            u = u + 0.25 * f(u, i if method == "stack" else 0)
    elif method == "ode":
        for _ in range(2):
            a = f(u)
            b = f(u + 0.25 * a)
            c = f(u + 0.25 * b)
            d = f(u + 0.5 * c)
            u = u + (a + 2 * b + 2 * c + d) / 12
    else:
        raise ValueError(method)
    return u


def fit(y, z, h, method, seed):
    torch.manual_seed(seed)
    p = initialize(method)
    opt = torch.optim.AdamW(list(p.values()), lr=0.004)
    Y, Z, H = [torch.tensor(x, dtype=torch.float32) for x in (y, z, h[:-1])]
    H = H / H.norm(dim=0).clamp(min=1e-4)
    gen = torch.Generator().manual_seed(seed + 100)
    trace = []
    for step in range(400):
        for g in opt.param_groups:
            g["lr"] = 0.0003 + 0.0037 * (0.5 + 0.5 * np.cos(step * np.pi / 400))
        ids = torch.randint(len(y) - 127, (4, 1), generator=gen) + torch.arange(128)[None]
        delta = forward(Z[ids], p, method) - Y[ids]
        loss = delta.square().mean() + 0.5 * (delta @ H).square().mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(p.values()), 1.0)
        opt.step()
        if step % 100 == 0 or step == 399:
            trace.append(float(loss.detach()))
    params = {k: x.detach().numpy() for k, x in p.items()}
    with torch.no_grad():
        out = forward(Z[None, :128], p, method)[0].numpy()
    np.testing.assert_allclose(
        predict(z[:128].astype(float), params, method, steps=2), out, rtol=1e-5, atol=2e-6
    )
    return params, trace


def train():
    torch.set_num_threads(1)
    head, w = heads()
    PUBLIC.mkdir(parents=True, exist_ok=True)
    for task in (9, 2, 5):
        h = json.loads(open("results/states-train.json").read())[str(task)]
        y = np.load(verify(trajectory_path(task, "train"), h["sha256"]))
        n = json.loads(open("results/states-test.json").read())[str(task)]["shape"][0]
        cap = cap_for(task, 2)
        k = max(j for j in range(2, 65) if width(n, j) + 32 <= cap)
        for mode in range(2):
            start = clock()
            table = build(y, head, mode, k)
            ids = assign(signal(y, head, mode), table.astype(float))
            z = table[ids, :24]
            init = clock() - start
            for m in METHODS:
                dest = model_path(task, mode, m)
                info = TRACES / (dest.stem + ".json")
                if info.exists():
                    verify(dest, json.loads(info.read_text())["sha256"])
                    continue
                start = clock()
                params, trace = (
                    ({}, []) if m == "identity" else fit(y, z, head, m, 7291 + task + mode * 20)
                )
                np.savez(
                    dest, tag=[task, mode, METHODS.index(m), k], centers=table[:, :24], **params
                )
                sec = clock() - start
                save_json(
                    info,
                    dict(
                        task=task,
                        method=m,
                        mode=mode,
                        k=k,
                        trace=trace,
                        train_s=sec,
                        codebook_s=init,
                        writer_extra=table[:, 24:].nbytes,
                        bytes=dest.stat().st_size,
                        sha256=digest(dest),
                        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    ),
                )
                print(task, mode, m, k, round(sec, 2), flush=True)
            np.save(PUBLIC / f"{task}-{mode}.npy", table)


if __name__ == "__main__":
    train()
