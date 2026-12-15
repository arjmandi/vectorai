"""Two matched supervised adaptations of the 32M reader."""

import argparse
import math
import time

import numpy as np
import torch
from safetensors.torch import save_file

from src.race import loss

from .common import write
from .hop_data import titles
from .race_data import HOME, Volume, encode, tokenizer
from .race_model import checkpoint, forward, model

SEED = 19841


def prepare(epoch, smoke=False):
    data = []
    rng = np.random.default_rng(SEED + epoch)
    t = tokenizer()
    for j in titles("train")[:1] if smoke else titles("train"):
        v = Volume(j)
        for pairs, c, p, missing, i in v.examples(rng):
            tok = encode(t, pairs)
            data.append((tok, c, p, missing, max(map(len, tok)), j, i))
    return data


def chunks(data, epoch, batch):
    rng = np.random.default_rng(SEED * 3 + epoch)
    work = []
    for p in range(1, 5):
        d = [r for r in data if r[2] == p]
        if not d:
            continue
        length = np.array([r[4] for r in d]) + rng.normal(0, 12, len(d))
        ix = np.argsort(length, kind="stable")
        for a in range(0, len(d), batch):
            work.append([d[k] for k in ix[a : a + batch]])
    rng.shuffle(work)
    return work


def train(name, epochs=3, batch=3, smoke=False):
    start = time.perf_counter()
    torch.manual_seed(SEED)
    net = model().train()
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2.5e-5, weight_decay=0.01)
    print("prepared model", sum(p.numel() for p in params), time.perf_counter() - start, flush=True)
    stats = []
    HOME.mkdir(exist_ok=True)
    for epoch in range(1, epochs + 1):
        prep = time.perf_counter()
        data = prepare(epoch, smoke)
        steps = chunks(data, epoch, batch)
        if smoke:
            steps = steps[:5]
        start = time.perf_counter()
        n = epochs * len(steps)
        warm = max(2, int(0.06 * n))
        total = 0.0
        size = 0
        words = 0
        seen = 0
        cap = 0
        pairs = 0
        print(name, epoch, len(data), len(steps), sum(r[3] for r in data), start - prep, flush=True)
        for it, group in enumerate(steps, 1):
            required = group[0][2]
            tokens = [x for r in group for x in r[0]]
            cost = torch.from_numpy(np.stack([r[1] for r in group]))
            a = it + (epoch - 1) * len(steps)
            factor = min(1.0, a / warm) * (
                0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * max(0, a - warm) / max(1, n - warm)))
            )
            for g in opt.param_groups:
                g["lr"] = 2.5e-5 * factor
            opt.zero_grad(set_to_none=True)
            z = forward(net, tokens).view(len(group), -1)
            objective = loss(z, cost, required, name).mean()
            objective.backward()
            mag = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            total += objective.item() * len(group)
            size += len(group)
            words += int(cost.sum())
            seen += sum(map(len, tokens))
            cap += max(map(len, tokens)) * len(tokens)
            pairs += len(tokens)
            if it % 20 == 0 or it == len(steps) or smoke:
                secs = time.perf_counter() - start
                print(
                    name,
                    epoch,
                    it,
                    round(total / size, 4),
                    round(mag.item(), 3),
                    round(secs, 2),
                    round(seen / secs),
                    flush=True,
                )
        if smoke:
            continue
        file = checkpoint(name, epoch)
        save_file(
            {k: p.detach().contiguous() for k, p in net.named_parameters() if p.requires_grad}, file
        )
        stats.append(
            dict(
                kind=name,
                epoch=epoch,
                queries=size,
                pairs=pairs,
                steps=len(steps),
                forced=sum(r[3] for r in data),
                words=words,
                tokens=seen,
                padded=cap,
                prepare=start - prep,
                seconds=time.perf_counter() - start,
                loss=total / size,
                params=sum(p.numel() for p in params),
                bytes=file.stat().st_size,
            )
        )
        write("race_fit_" + name, stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=["direct", "survival"])
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(3)
    train(args.name, epochs=1 if args.smoke else 3, smoke=args.smoke)
