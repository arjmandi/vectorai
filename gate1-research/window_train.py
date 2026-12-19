"""Train only on the train collection. Same batch indices and seed for each public law."""

import json
import resource
from time import perf_counter as clock

import numpy as np
import torch
from window_basis import frame
from window_data import ROOT
from window_encode import CACHE, load
from window_fit import fields, prior
from window_model import HEADS, KEY, SPAN, STEPS, VALUE, D, features, run, windows
from window_wire import METHODS, PROFILES, fit, initial, reduce_events

from common import digest, save_json, verify

TRACE = ROOT / "window-train.json"
N = 850
BATCH = 32
SEED = 4095226
ORDER = ("ode", "one", "tied", "stack", "point", "frozen", "deep")


def path(m):
    return CACHE / f"net-{m}.npz"


def deployed(m):
    if m == "mean":
        return None
    h = json.loads(TRACE.read_text())["models"][m]
    with np.load(verify(path(m), h["sha256"])) as q:
        return dict(q)


def examples(y, off, h, p):
    f = fields(y, h)
    pre = reduce_events(f, off, p)
    rows = []
    for cap in (11200, 12800):
        for profile in PROFILES:
            blob, info = fit(y, f, off, p, cap, profile, pre)
            assert not info["empty"]
            x, bound, conf, _, profile = initial(blob, p)
            assert np.array_equal(bound, off)
            a = features(x, off, conf, profile, h)
            targets = (y - x) @ h["basis"]
            t, m = windows(np.column_stack((a, targets)))
            rows.append(t[m.all(1)])
            print(
                "train payload", cap, profile, len(t), info["protected"], info["bits"], flush=True
            )
    return torch.from_numpy(np.concatenate(rows))


def params(m, inputs, outputs):
    torch.manual_seed(SEED)

    def weight(i, j, scale=1.0):
        return torch.randn(i, j) * (scale / np.sqrt(i))

    p = dict(
        init=weight(inputs, D),
        initb=torch.zeros(D),
        out=weight(D, outputs, 0.13),
        outb=torch.zeros(outputs),
    )
    for j in range(4 if m == "stack" else 1):
        a = f"l{j}_"
        width = D * 2
        if m != "point":
            p[a + "att"] = weight(D, HEADS * (KEY * 2 + VALUE))
            p[a + "bias"] = torch.zeros(HEADS, SPAN, SPAN)
            width += HEADS * VALUE
        p.update(
            {
                a + "a": weight(width, 96),
                a + "b": torch.zeros(96),
                a + "c": weight(96, D, 0.6),
                a + "d": torch.zeros(D),
            }
        )
    return {k: x.requires_grad_() for k, x in p.items()}


def attention(u, p, a):
    qkv = u @ p[a + "att"]
    q, k, v = qkv.split([HEADS * KEY, HEADS * KEY, HEADS * VALUE], -1)

    def split(t):
        return t.reshape(len(t), SPAN, HEADS, -1).transpose(1, 2)

    q, k, v = map(split, (q, k, v))
    scores = (q @ k.transpose(-1, -2)) * (1 / np.sqrt(KEY)) + p[a + "bias"]
    return scores.softmax(-1), v


def predict(x, p, m):
    h = torch.tanh(x @ p["init"] + p["initb"])
    frozen = attention(h, p, "l0_")[0] if m == "frozen" else None

    def f(u, i=0):
        a = f"l{i}_"
        if m == "point":
            z = torch.cat((u, h), -1)
        else:
            alpha, v = attention(u, p, a)
            if frozen is not None:
                alpha = frozen
            context = (alpha @ v).transpose(1, 2).reshape(len(u), SPAN, HEADS * VALUE)
            z = torch.cat((u, h, context), -1)
        return torch.tanh(z @ p[a + "a"] + p[a + "b"]) @ p[a + "c"] + p[a + "d"] - 0.5 * (u - h)

    u = h
    if m == "ode":
        for _ in range(STEPS):
            a = f(u)
            b = f(u + a / (2 * STEPS))
            c = f(u + b / (2 * STEPS))
            d = f(u + c / STEPS)
            u = u + (a + 2 * b + 2 * c + d) / (6 * STEPS)
    else:
        layers = {"one": 1, "point": 1, "tied": 4, "frozen": 4, "stack": 4, "deep": 16}[m]
        for j in range(layers):
            u = u + f(u, j if m == "stack" else 0) / layers
    return u @ p["out"] + p["outb"]


def train(m, bank, h):
    t = clock()
    rank = h["basis"].shape[1]
    normal = torch.from_numpy(h["basis"].T @ h["weights"][:, :25])
    p = params(m, bank.shape[-1] - rank, rank)
    steps = torch.randint(len(bank), (N, BATCH), generator=torch.Generator().manual_seed(SEED + 7))
    opt = torch.optim.AdamW(p.values(), lr=0.004, weight_decay=0.008)
    history = []
    for j, idx in enumerate(steps):
        opt.param_groups[0]["lr"] = 0.0003 + 0.0037 * 0.5 * (1 + np.cos(np.pi * j / N))
        batch = bank[idx]
        obs = batch[:, :, :-rank]
        target = batch[:, :, -rank:]
        error = predict(obs, p, m) - target
        loss = (error.square().sum(-1) + 8 * (error @ normal).square().sum(-1)).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(p.values()), 2.0)
        opt.step()
        if (j + 1) % 100 == 0 or j + 1 == N:
            measurement = [
                j + 1,
                float(loss.detach()),
                float(error.detach().square().sum(-1).mean()),
                clock() - t,
            ]
            history.append(measurement)
            print(m, *[round(x, 3) for x in measurement], flush=True)
    np.savez(path(m), **{k: v.detach().numpy() for k, v in p.items()})
    dur = clock() - t
    with torch.no_grad():
        target = predict(obs, p, m).numpy()
    with np.load(path(m)) as z:
        trial = run(
            obs.reshape(-1, obs.shape[-1]).numpy().astype("f8"),
            {k: v.astype(float) for k, v in z.items()},
            m,
        )
    mismatch = float(np.max(np.abs(trial - target.reshape(trial.shape))))
    assert mismatch < 1e-4
    return dict(
        model_bytes=path(m).stat().st_size,
        sha256=digest(path(m)),
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        parameters=sum(v.numel() for v in p.values()),
        train_s=dur,
        history=history,
        reader_difference=mismatch,
    )


def main():
    torch.set_num_threads(1)
    h = frame()
    p = prior()
    p["center"] = h["center"]
    start = clock()
    y, meta = load("train")
    bank = examples(y, meta["offsets"], h, p)
    info = dict(
        batches=BATCH,
        seed=SEED,
        updates=N,
        examples=tuple(bank.shape),
        preparation=clock() - start,
        models={},
    )
    if TRACE.exists():
        info = json.loads(TRACE.read_text())
    for m in ORDER:
        if m in info["models"]:
            deployed(m)
            continue
        info["models"][m] = train(m, bank, h)
        save_json(TRACE, info)
    assert set(METHODS) == set(info["models"]) | {"mean"}


if __name__ == "__main__":
    main()
