"""Counts and position profiles for a prospective summary, with unseen targets."""

import argparse
import time

import numpy as np
import torch
from catboost import CatBoostRegressor
from safetensors.torch import load_file, save_file
from torch import nn

from src.alignment_fit import compress, partition

from .alignment_data import parts
from .alignment_inputs import AREA, read
from .common import write
from .edit_data import FIT
from .ladder_data import VALID

KIND = ("count", "change", "area")
SEED = 53401
STEPS = (5, 12, 22)
TEMP = (20.0, 106.0, 174.0)
MEAN = AREA / "basis.npz"


def model(name, ep):
    return AREA / f"map-{name}-{ep}.safetensors"


def tree(mode, k):
    return AREA / f"unit-{mode}-{k}.cbm"


def predictions(part):
    return AREA / f"predicted-{part}.npz"


def fit_data():
    a = []
    b = []
    c = []
    for p in FIT:
        docs = read(p)
        y = read(p, True)
        assert np.array_equal(docs["names"], y["names"]) and np.array_equal(docs["ptr"], y["ptr"])
        a.append(docs["x"])
        b.append(y["h"])
        c.append(np.repeat(y["size"], np.diff(y["ptr"]), axis=0))
    return np.concatenate(a), np.concatenate(b), np.concatenate(c)


def target(x, h, size):
    ok = h[:, :, 0].sum(-1, dtype="d")
    n = x[:, 0, None].clip(min=1)
    if np.any(ok > np.minimum(n, size)):
        raise ValueError("Invalid match counts")
    coverage = ok / n
    similarity = 2 * ok / (size + n)
    ratio = np.log(np.maximum(1, size) / np.array(TEMP)[None, :])
    return np.concatenate([coverage, similarity, ratio], axis=1).astype("f")


def stored(name):
    return AREA / f"train-{name}.npz"


def prepare():
    start = time.perf_counter()
    x, h, s = fit_data()
    marks = target(x, h, s)
    mu = x.mean(0, dtype="d").astype("f")
    sd = x.std(0, dtype="d").clip(min=1.0e-6).astype("f")
    basis = np.stack([partition(h[:, j]) for j in range(3)])
    np.savez(
        MEAN, basis=basis, mu=mu, sd=sd, offset=marks.mean(0), scale=marks.std(0).clip(min=0.01)
    )
    np.savez(stored("count"), x=scale(x, mu, sd), y=marks, active=h[:, :, 0].sum(-1) > 0)
    print("basis", len(x), round(time.perf_counter() - start, 3), flush=True)
    records = []
    for kind in ("change", "area"):
        gs = []
        locations = []
        for j in range(3):
            start = time.perf_counter()
            g, v, norm = compress(h[:, j], basis[j], kind == "area")
            div = max(1.0e-6, np.trace(g) / len(g) - np.mean(g))
            # Center to keep per-minibatch dynamic range small. The common
            # constant omitted here is independent of every mixture weight.
            gs.append((g - g.mean(1, keepdims=True) - g.mean(0, keepdims=True) + g.mean()) / div)
            locations.append(
                (v - v.mean(1, keepdims=True) - g.mean(0, keepdims=True) + g.mean()) / div
            )
            records.append(
                dict(
                    kind=kind,
                    level=j,
                    units=len(x),
                    atoms=int(h[:, j].sum()),
                    positive=int((h[:, j, 0].sum(1) > 0).sum()),
                    templates=len(g),
                    mean_length=s[:, j].mean(),
                    label_dim=h.shape[-1] * (h.shape[-1] + 1) // 2,
                    scale=div,
                    squared=norm.mean(),
                    elapsed=time.perf_counter() - start,
                )
            )
            print(kind, j, round(records[-1]["elapsed"], 3), flush=True)
        np.savez(
            stored(kind), gram=np.array(gs, "f"), moment=np.stack(locations, axis=1).astype("f")
        )
    write("alignment_basis", records)


def scale(x, mu, sd):
    return ((x - mu) / sd).clip(-7, 7).astype("f")


class Head(nn.Module):
    def __init__(self, width, kind):
        super().__init__()
        self.kind = kind
        self.network = nn.Sequential(
            nn.Linear(width, 128),
            nn.SiLU(),
            nn.Dropout(0.16),
            nn.Linear(128, 80),
            nn.SiLU(),
            nn.Dropout(0.085),
            nn.Linear(80, 9 if kind == "count" else 96),
        )

    def forward(self, x):
        z = self.network(x)
        if self.kind == "count":
            return z
        return z.reshape(-1, 3, 32).softmax(2)


def learn(kind, quick=False):
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    with np.load(stored("count")) as f:
        x = torch.from_numpy(f["x"])
        valid = torch.from_numpy(f["active"])
        y = torch.from_numpy(f["y"])
    if kind == "count":
        with np.load(MEAN) as f:
            y = (y - torch.from_numpy(f["offset"])) / torch.from_numpy(f["scale"])
    else:
        with np.load(stored(kind)) as f:
            gram = torch.from_numpy(f["gram"])
            v = torch.from_numpy(f["moment"])
    net = Head(x.shape[1], kind)
    logs = []
    steps = 1 if quick else max(STEPS)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.03)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1.0e-4)
    for ep in range(1, steps + 1):
        start = time.perf_counter()
        total = 0.0
        for ix in torch.randperm(len(x), generator=gen).split(384):
            z = net(x[ix])
            if kind == "count":
                cost = (z - y[ix]).square()
            else:
                q = torch.bmm(z.transpose(0, 1), gram).transpose(0, 1)
                cost = ((q - 2 * v[ix]) * z).sum(2) * valid[ix]
            loss = cost.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0, error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach()) * len(ix)
        decay.step()
        logs.append(
            dict(
                model=kind,
                epoch=ep,
                units=len(x),
                loss=total / len(x),
                train=time.perf_counter() - start,
                parameters=sum(p.numel() for p in net.parameters()),
            )
        )
        if ep in STEPS and not quick:
            save_file(net.state_dict(), model(kind, ep))
        print(kind, ep, round(total / len(x), 5), round(logs[-1]["train"], 3), flush=True)
    if not quick:
        write("alignment_learning_" + kind, logs)


def direct():
    x, h, s = fit_data()
    y = target(x, h, s)
    del h, s
    logs = []
    for i, kind in enumerate(("fraction", "score", "length")):
        for j in range(3):
            start = time.perf_counter()
            net = CatBoostRegressor(
                iterations=200,
                depth=6,
                border_count=64,
                learning_rate=0.087,
                random_seed=SEED,
                verbose=False,
                l2_leaf_reg=6.0,
                allow_writing_files=False,
                thread_count=2,
            )
            net.fit(x, y[:, 3 * i + j])
            net.save_model(str(tree(kind, j)))
            logs.append(
                dict(
                    kind=kind,
                    level=j,
                    units=len(x),
                    elapsed=time.perf_counter() - start,
                    bytes=tree(kind, j).stat().st_size,
                )
            )
            write("alignment_direct_fit", logs)
            print(kind, j, round(logs[-1]["elapsed"], 3), flush=True)


def decode(x, y, ptr):
    # All quantities are predicted. Only the length of the actual source is known.
    n = x[:, 0, None]
    size = np.array(TEMP)[None, :] * np.exp(y[:, 6:9].clip(-3, 2))
    size = np.repeat(
        np.add.reduceat(size, ptr[:-1], axis=0) / np.diff(ptr)[:, None], np.diff(ptr), axis=0
    )
    first = y[:, :3].clip(0, 1) * n
    second = y[:, 3:6].clip(0, 1) * (n + size) * 0.5
    return np.stack([np.minimum(first, size), np.minimum(second, np.minimum(n, size)), size], 2)


@torch.inference_mode()
def apply(part):
    a = read(part)
    x = a["x"]
    with np.load(MEAN) as cfg:
        v = torch.from_numpy(scale(x, cfg["mu"], cfg["sd"]))
        scale_out = cfg["scale"]
        center = cfg["offset"]
    values = {}
    logs = []

    def record(label, start, stop):
        logs.append(
            dict(
                part=part,
                method=label,
                articles=len(a["names"]),
                units=len(x),
                score=stop - start,
                bytes=values[label].nbytes,
            )
        )

    for kind in KIND:
        for ep in STEPS:
            net = Head(x.shape[1], kind)
            net.load_state_dict(load_file(model(kind, ep)))
            net.eval()
            t = time.perf_counter()
            raw = torch.cat([net(q) for q in v.split(1024)]).numpy()
            name = kind + str(ep)
            if kind == "count":
                raw = decode(x, raw * scale_out + center, a["ptr"])
            values[name] = raw.astype("f")
            record(name, t, time.perf_counter())
    raw = []
    seconds = 0.0
    for mode in ("fraction", "score", "length"):
        for j in range(3):
            net = CatBoostRegressor().load_model(str(tree(mode, j)))
            t = time.perf_counter()
            raw.append(net.predict(x, thread_count=1))
            seconds += time.perf_counter() - t
    values["direct"] = decode(x, np.stack(raw, 1), a["ptr"]).astype("f")
    record("direct", 0, seconds)
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError("Nonfinite forecast")
    np.savez(predictions(part), names=a["names"], ptr=a["ptr"], **values)
    print(part, len(a["names"]), len(x), flush=True)
    return logs


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("task", choices=["prepare", "pilot", "learn", "direct", "val", "test"])
    a = arg.parse_args().task
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if a == "prepare":
        prepare()
    elif a in ("pilot", "learn"):
        for name in KIND:
            learn(name, a == "pilot")
    elif a == "direct":
        direct()
    else:
        rows = [r for p in (VALID if a == "val" else parts()) for r in apply(p)]
        write("alignment_pred_" + a, rows)
