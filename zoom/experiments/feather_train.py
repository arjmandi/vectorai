"""Train two compact readers sharing the same pre-indexed words and the same teacher."""

import gc
import json
import resource
import sys
from hashlib import sha256
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from src.beacon import require
from src.feather_net import MODES, Reader
from src.gather import Map, normalized, pack
from src.velocity_store import check_seals

from .aperture_head import FIT, HOME, OUT, Pairs, decide, loss
from .common import write
from .distill import Examples, objective
from .nearby_data import file_digest

WARM = OUT / "aperture-main.safetensors"
SEED = 604117
BATCH = 64
EPOCHS = 6


def document(x, w):
    """Reuse the 96-dimensional locator code and the 64-dimensional term representation."""
    term = Map()
    data = np.empty((len(x), 160), np.float16)
    for begin in range(0, len(x), 4096):
        part = slice(begin, begin + 4096)
        a = x[part].float()
        value = (
            torch.nn.functional.linear(
                torch.nn.functional.layer_norm(a, (384,)), w["doc.weight"], w["doc.bias"]
            )
            .numpy()
            .astype("f2")
        )
        scale = np.maximum(0.0001, np.abs(value).max(1, keepdims=True)).astype("f") / 127
        code = np.rint(value / scale).clip(-127, 127).astype(np.int8)
        data[part, :96] = code.astype("f2") * scale.astype("f2")
        data[part, 96:] = normalized(pack(term.forward(x[part].numpy())))
    require(np.isfinite(data).all(), "Bad document table")
    return torch.from_numpy(data)


def prepare(split, teach=True):
    obj = Examples(split) if teach else Pairs(split).labels()
    obj.d.data = document(obj.d.data, load_file(str(WARM)))
    q, g = Map().forward(obj.q.data.numpy(), True)
    obj.term = torch.from_numpy(q)
    obj.gate = torch.from_numpy(g)
    return obj


def inputs(p, rows):
    q, word, mask, ref, d, name, valid = p.batch(rows)
    a = rows[:, 0]
    ind = torch.from_numpy(p.q.ptr[a, None] + np.where(mask.numpy(), np.arange(mask.shape[1]), 0))
    return q, word, mask, ref, d, name, valid, p.term[ind], p.gate[ind]


def batches(p, rows, rng):
    extent = p.d.length[rows[:, 1]] + rng.normal(size=len(rows)) * 5.0
    rank = np.argsort(extent, kind="stable")
    batches = [rank[j : j + BATCH] for j in range(0, len(rank), BATCH)]
    rng.shuffle(batches)
    return batches


@torch.inference_mode()
def validate(net, p, rows):
    net.eval()
    total = 0.0
    center = exact = seen = 0
    for j in range(0, len(rows), BATCH):
        a = rows[j : j + BATCH]
        pred = net(*inputs(p, a))
        answer = torch.from_numpy(a[:, 2:].copy()).long()
        total += float(loss(pred, answer)) * len(a)
        _, mass = decide(pred)
        mid = mass.argmax(1) + 1
        center += int(((mid >= answer[:, 0]) & (mid <= answer[:, 1])).sum())
        exact += int(((pred[:, :, :2].argmax(1) + 1) == answer).all(1).sum())
        seen += int((answer[:, 0] > 0).sum())
    return dict(
        validation=len(rows),
        positive=seen,
        objective=total / len(rows),
        center=center / seen,
        edges=exact / seen,
    )


def path(mode, smoke=False):
    require(mode in MODES, "Unspecified model")
    return (HOME if smoke else OUT) / f"feather-{mode}.safetensors"


def learn(net, opt, p, epoch, offset, blocks, epochs, rng, smoke, shuffle):
    records = p.train(rng, 0.45, limit=384 if smoke else None)
    batches0 = batches(p, records, rng)
    start = perf_counter()
    net.train()
    cumulative = 0.0
    seen = 0
    for j, part in enumerate(batches0):
        rows = records[part]
        shuffle.update(p.split.encode())
        shuffle.update(rows.tobytes())
        f = (epoch + (offset + j / len(batches0)) / blocks) / epochs
        for group, lr in zip(opt.param_groups, [0.00045, 0.0018], strict=True):
            group["lr"] = (
                lr
                * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * f)))
                * min(1.0, (1 + epoch * 500 + offset * 100 + j) / 36)
            )
        opt.zero_grad(set_to_none=True)
        prediction = net(*inputs(p, rows))
        soft, visible = p.targets(rows, prediction.shape[1])
        target = torch.from_numpy(rows[:, 2:].copy()).long()
        v = objective(prediction, target, soft, visible)
        v.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        seen += len(rows)
        cumulative += float(v.detach()) * len(rows)
        if j == 0 or (j + 1) % 64 == 0 or j + 1 == len(batches0):
            print(
                net.mode,
                epoch,
                p.split,
                j + 1,
                len(batches0),
                round(cumulative / seen, 5),
                round(perf_counter() - start, 2),
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                flush=True,
            )
    return cumulative, seen


def fingerprint(net):
    h = sha256()
    for k, v in sorted(net.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().numpy().tobytes())
    return h.hexdigest()


def run(mode, smoke=False):
    check_seals("FEATHER-PLAN", "FEATHER-FIT-PLAN", "FEATHER-CODE", "GATHER-FIT")
    t = perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = Reader(mode)
    net.initialize(load_file(str(WARM)))
    initial = fingerprint(net)
    count = sum(x.numel() for x in net.parameters())
    opt = torch.optim.AdamW(
        [
            dict(params=[v for k, v in net.named_parameters() if k.startswith("refine.") == flag])
            for flag in [False, True]
        ],
        lr=0.00045,
        weight_decay=0.025,
    )
    valid = prepare("tune", False)
    rows = valid.train(np.random.default_rng(77), neg=0.4, limit=96 if smoke else 2048)
    rows = rows[np.argsort(valid.d.length[rows[:, 1]], kind="stable")]
    epochs = 1 if smoke else EPOCHS
    best = float("inf")
    history = []
    for epoch in range(epochs):
        shuffle = sha256()
        panels = ["fit"] if smoke else list(rng.permutation(FIT))
        cumulative = 0.0
        seen = 0
        for offset, split in enumerate(panels):
            p = prepare(str(split))
            amount, n = learn(net, opt, p, epoch, offset, len(panels), epochs, rng, smoke, shuffle)
            cumulative += amount
            seen += n
            del p
            gc.collect()
        score = validate(net, valid, rows)
        improved = score["objective"] < best
        if improved:
            best = score["objective"]
            save_file(net.state_dict(), str(path(mode, smoke)))
            stamp = fingerprint(net)
        result = dict(
            mode=mode,
            epoch=epoch,
            fit=seen,
            objective_fit=cumulative / seen,
            **score,
            improved=int(improved),
            parameters=count,
            initial=initial,
            order=shuffle.hexdigest(),
            validation_rows=sha256(rows.tobytes()).hexdigest(),
            seconds=perf_counter() - t,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        history.append(result)
        print("validation", json.dumps(result), flush=True)
    name = path(mode, smoke)
    net.load_state_dict(load_file(str(name)))
    require(fingerprint(net) == stamp, "Changed chosen parameters")
    result = validate(net, valid, rows)
    require(result["objective"] == best, "Validation did not replay")
    if not smoke:
        write(
            "feather_" + mode,
            [
                dict(**r, chosen=stamp, bytes=name.stat().st_size, weights=file_digest(name))
                for r in history
            ],
        )


if __name__ == "__main__":
    require(
        len(sys.argv) in (2, 3) and sys.argv[2:] in ([], ["pilot"]),
        "Specify equilibrium or step, optionally pilot",
    )
    run(sys.argv[1], len(sys.argv) == 3)
