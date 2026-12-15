"""Calibrate a fixed cheap full-list ranker, with matched network and schedules."""

import argparse
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from src.fragment_rank import marks
from src.race_learning import Correction, append, objective

from .common import write
from .fragment_fit import rows
from .hop_data import titles
from .race_data import HOME, Volume, gold

SEED = 71891
ARMS = ("local", "solo", "ordered", "combined", "integral", "joint", "same", "mean")
EPOCHS = (3, 7, 12)
SCALE = HOME / "calibrators.npz"


def ckpt(arm, epoch):
    return HOME / f"correct-{arm}-{epoch}.safetensors"


def pred(arm, epoch, j):
    return HOME / f"correct-{arm}-{epoch}-{j}.npy"


def data(j, train=False):
    v = Volume(j)
    w = v.words[v.ids]
    base = v.prior
    x = np.concatenate([rows(j, "full"), append(base, w)], axis=2)
    if not train:
        return x, base, w
    if j not in titles("train"):
        raise ValueError("Not a fitting title")
    align, hit, need = marks(gold(j), v.ids)
    present = hit.sum(1) == need
    i = align[present]
    target = np.argsort(~hit[present], axis=1, kind="stable")
    return x[i], base[i], w[i], target, need[present]


def prepare(smoke=False):
    HOME.mkdir(exist_ok=True)
    blocks = []
    sums = 0.0
    squares = 0.0
    n = 0
    for j in titles("train")[:2] if smoke else titles("train"):
        x, a, w, p, m = data(j, True)
        sums += x.sum((0, 1), dtype="d")
        squares += np.square(x).sum((0, 1), dtype="d")
        n += x.size // x.shape[-1]
        blocks.append((x.astype("f2"), a, w, p, m))
    mu = (sums / n).astype("f")
    sd = np.sqrt(np.maximum(1e-8, squares / n - (sums / n) ** 2)).astype("f")
    a, w, p, m = [np.concatenate(v) for v in list(zip(*blocks, strict=True))[1:]]
    x = np.empty((*a.shape, len(mu)), "f2")
    k = 0
    for r in blocks:
        x[k : k + len(r[0])] = np.clip((r[0].astype("f") - mu) / sd, -6, 6)
        k += len(r[0])
    if not np.isfinite(x).all():
        raise ValueError("Check calibration features")
    if not smoke:
        np.savez(SCALE, mean=mu, sd=sd)
    return x, a, w, p, m


def fit(arm, blocks, smoke=False):
    x, a, w, p, m = blocks
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = Correction(x.shape[-1], arm != "local")
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.03)
    report = []
    for epoch in range(1, 2 if smoke else EPOCHS[-1] + 1):
        steps = []
        for k in range(1, 5):
            idx = rng.permutation(np.flatnonzero(m == k))
            steps += [idx[u : u + 24] for u in range(0, len(idx), 24)]
        rng.shuffle(steps)
        total = 0.0
        reg = 0.0
        n = 0
        t = time.perf_counter()
        duration = 0.0
        for ix in steps:
            budget = int(rng.choice((128, 256, 512, 1024)))
            base = torch.from_numpy(a[ix])
            f = torch.from_numpy(x[ix]).float()
            change = net(f, base)
            start = time.perf_counter()
            terms = objective(base + change, w[ix], torch.from_numpy(p[ix]), m[ix[0]], budget, arm)
            duration += time.perf_counter() - start
            penalty = change.square().mean()
            loss = terms.mean() + 0.02 * penalty
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += terms.detach().sum().item()
            reg += penalty.detach().item() * len(ix)
            n += len(ix)
        secs = time.perf_counter() - t
        if epoch in EPOCHS and not smoke:
            save_file(net.state_dict(), ckpt(arm, epoch))
        report.append(
            dict(
                arm=arm,
                epoch=epoch,
                queries=n,
                sites=n * 512,
                width=f.shape[-1],
                supervised=sum(m),
                steps=len(steps),
                seconds=secs,
                loss_time=duration,
                loss=total / n,
                rms=(reg / n) ** 0.5,
            )
        )
        if not smoke:
            write("race_fit_correct_" + arm, report)
        print(arm, epoch, n, round(total / n, 5), round(reg / n, 4), round(secs, 2), flush=True)


def normalize(x, avg, sd):
    x = np.clip((x.astype("f2").astype("f") - avg) / sd, -6, 6)
    return torch.from_numpy(x.astype("f2")).float()


@torch.inference_mode()
def predict(part, pairs):
    with np.load(SCALE) as u:
        mu, sd = u["mean"], u["sd"]
    models = []
    for arm, ep in pairs:
        net = Correction(len(mu), arm != "local")
        net.load_state_dict(load_file(str(ckpt(arm, ep))))
        models.append(net.eval())
    report = []
    for j in titles(part):
        x, a, _ = data(j)
        start = time.perf_counter()
        v = normalize(x, mu, sd)
        base = torch.from_numpy(a)
        setup = time.perf_counter() - start
        for net, (name, k) in zip(models, pairs, strict=True):
            begin = time.perf_counter()
            result = torch.cat(
                [net(v[i : i + 24], base[i : i + 24]) for i in range(0, len(a), 24)]
            ).numpy()
            t = time.perf_counter() - begin
            assert np.isfinite(result).all()
            np.save(pred(name, k, j), result)
            report.append(dict(book=j, n=len(a), method=name, epoch=k, prepare=setup, seconds=t))
        print(j, len(a), len(models), flush=True)
        write("race_forecast_" + part, report)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("part", choices=["smoke", "fit", "val", "test"])
    arg.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = arg.parse_args()
    torch.set_num_threads(2)
    if args.part in ("fit", "smoke"):
        blocks = prepare(args.part == "smoke")
        for arm in args.arms:
            fit(arm, blocks, args.part == "smoke")
    else:
        predict(args.part, [(arm, k) for arm in args.arms for k in EPOCHS])
