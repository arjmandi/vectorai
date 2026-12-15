"""Critical gap ranking with a trainable Ettin cross-encoder on M-series Macs."""

import argparse
import math
import time

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

from src.data import CACHE, RESULTS
from src.net import Net

from .common import write

HOME = CACHE / "novel_encoding"


class Text:
    def __init__(self, split):
        with np.load(HOME / f"critical_{split}.npz") as f:
            self.ids = f["ids"]
            self.ptr = f["ptr"]
            self.index = f["rows"]
            self.locations = f["centers"]
            self.prior = f["prior"]
            self.length = np.diff(self.ptr).reshape(self.locations.shape)

    def inputs(self, selected):
        width = math.ceil(int(self.length.ravel()[selected].max()) / 8) * 8
        t = np.arange(width)
        positions = self.ptr[selected, None] + t
        mask = positions < self.ptr[selected + 1, None]
        return np.where(mask, self.ids[np.where(mask, positions, 0)], 50283).astype("i")


def train(tag, last=7, batch=10, count=3, lr=3.0e-5, epochs=1, limit=0):
    mx.random.seed(7013)
    rng = np.random.default_rng(9541)
    data = Text("adapt")
    if not 2 <= count <= 4 or not 1 <= last <= 10:
        raise ValueError("Invalid training shape")
    net = Net("ettin")
    base = {
        k: v
        for k, v in net.w.items()
        if k.startswith("embeddings")
        or (k.startswith("layers.") and int(k.split(".")[1]) < net.layers - last)
    }
    weights = {k: v.astype(mx.float32) for k, v in net.w.items() if k not in base}
    print(tag, len(data.index), sum(v.size for v in weights.values()), flush=True)
    opt = optim.AdamW(learning_rate=lr, weight_decay=0.01, bias_correction=True)
    scale = 64.0

    def loss(w, inp):
        net.w = {**base, **{k: v.astype(mx.float16) for k, v in w.items()}}
        logits = net.forward(inp, None, inp != net.pad).astype(mx.float32).reshape(-1, count)
        return scale * mx.mean(mx.logsumexp(logits, axis=1) - logits[:, 0])

    step = mx.value_and_grad(loss)
    work = []
    idx = np.arange(len(data.index))
    if limit:
        idx = rng.permutation(idx)[:limit]
    for _ in range(epochs):
        rank = (
            np.argsort(rng.random((len(idx), 3)) + np.array([0.0, 0.0, 0.35]), axis=1)[
                :, : count - 1
            ]
            + 1
        )
        patch = 4 * idx[:, None] + np.column_stack([np.zeros(len(idx), int), rank])
        length = data.length.ravel()[patch].max(1)
        order = np.argsort(length + rng.normal(size=len(idx)) * 17)
        chunks = [patch[order[k : k + batch]] for k in range(0, len(idx), batch)]
        rng.shuffle(chunks)
        work.extend(chunks)
    n = len(work)
    warm = min(120, max(2, int(n * 0.07)))
    rows = []
    t0 = time.perf_counter()
    for j, ix in enumerate(work):
        x = data.inputs(ix.ravel())
        value, grad = step(weights, mx.array(x))
        grad, mag = optim.clip_grad_norm({k: g / scale for k, g in grad.items()}, 1.0)
        opt.learning_rate = (
            lr * min(1.0, (j + 1) / warm) * (0.12 + 0.88 * min(1.0, (n - j) / max(1, n - warm)))
        )
        weights = opt.apply_gradients(grad, weights)
        mx.eval(weights, opt.state, value, mag)
        cost = value.item() / scale
        if not math.isfinite(cost + mag.item()):
            raise ArithmeticError("Nonfinite loss")
        rows.append(
            dict(
                step=j + 1,
                rows=len(ix),
                tokens=(x != net.pad).sum(),
                padded=x.size,
                loss=cost,
                norm=mag.item(),
                elapsed=time.perf_counter() - t0,
            )
        )
        if j < 3 or (j + 1) % 100 == 0 or j + 1 == n:
            print(
                "trained",
                j + 1,
                n,
                round(np.mean([r["loss"] for r in rows[-100:]]), 4),
                round(time.perf_counter() - t0, 1),
                flush=True,
            )
        if (j + 1) % 500 == 0 or j + 1 == n:
            mx.save_safetensors(
                str(HOME / f"critical-{tag}.safetensors"),
                {k: v.astype(mx.float16) for k, v in weights.items()},
            )
            write(f"critical_train_{tag}", rows)


def evaluate(split, tag, batch=32):
    data = Text(split)
    net = Net("ettin")
    if tag != "base":
        net.w.update(mx.load(str(HOME / f"critical-{tag}.safetensors")))
        mx.eval(net.w)
    order = np.argsort(data.length.ravel(), kind="stable")
    values = np.empty(len(order), "f")
    work = 0
    t0 = time.perf_counter()
    for lo in range(0, len(order), batch):
        take = order[lo : lo + batch]
        x = data.inputs(take)
        values[take] = net.predict(x).reshape(-1)
        work += x.size
        if lo % 8192 == 0:
            print(tag, split, lo, len(order), round(time.perf_counter() - t0, 2), flush=True)
    report = dict(
        split=split,
        checkpoint=tag,
        sequences=len(order),
        tokens=len(data.ids),
        padded=work,
        seconds=time.perf_counter() - t0,
    )
    print(report, flush=True)
    write(f"critical_{tag}_{split}_cost", [report])
    assert np.isfinite(values).all()
    np.savez_compressed(
        RESULTS / f"critical_{tag}_{split}.npz",
        rows=data.index,
        loc=data.locations,
        prior=data.prior,
        logits=values.reshape(data.prior.shape),
        length=data.length,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--last", type=int, default=7)
    p.add_argument("--batch", type=int, default=10)
    p.add_argument("--count", type=int, default=3)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--lr", type=float, default=3.0e-5)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--tag", default="gap")
    p.add_argument("jobs", nargs="+", choices=["train", "val", "test"])
    a = p.parse_args()
    for task in a.jobs:
        if task == "train":
            train(a.tag, a.last, a.batch, a.count, a.lr, a.epochs, a.limit)
        else:
            evaluate(task, a.tag)
