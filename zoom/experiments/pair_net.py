"""Train an optional reranker on hard alternatives proposed by the lexical pair reader."""

import argparse
import math
import time

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

from src.data import CACHE
from src.net import Net

from .common import write


class Pairs:
    def __init__(self, split):
        with np.load(CACHE / f"joint-pair-{split}.npz") as f:
            self.x = f["ids"]
            self.ptr = f["offsets"]
            self.s = f["prior"]
            self.labels = f["hits"]
            self.n = f["lengths"]
            self.pairs = f["pairs"]
            self.size = np.diff(self.ptr).reshape(self.s.shape)
        self.split = split

    def batch(self, idx, pad):
        idx = idx.ravel()
        ln = self.ptr[idx + 1] - self.ptr[idx]
        width = math.ceil(int(ln.max()) / 8) * 8
        ids = np.full((len(idx), width), pad, np.int32)
        for i, j in enumerate(idx):
            ids[i, : ln[i]] = self.x[self.ptr[j] : self.ptr[j + 1]]
        return ids

    def run(self, net, which=None, batch=32):
        length = self.size.ravel()
        idx = (
            np.flatnonzero(np.arange(4)[None, :] < self.n[:, None])
            if which is None
            else np.asarray(which).ravel()
        )
        order = idx[np.argsort(length[idx], kind="stable")]
        out = np.zeros(self.s.size, "f")
        for lo in range(0, len(order), batch):
            sel = order[lo : lo + batch]
            inp = self.batch(sel, net.pad)
            out[sel] = net.predict(inp).reshape(-1)
        if not np.isfinite(out).all():
            raise ArithmeticError("Nonfinite results")
        return out.reshape(self.s.shape)


def score(net, split, tag):
    dst = CACHE / f"pair-model-{split}-{tag}.npy"
    if dst.exists():
        return
    p = Pairs(split)
    begin = time.perf_counter()
    x = p.run(net)
    np.save(dst, x)
    print(split, tag, len(p.n), round(time.perf_counter() - begin, 3), flush=True)


def train(iters=0, count=2, last=4, lr=3e-5, tag="fit", batch=8):
    mx.random.seed(983)
    rng = np.random.default_rng(1284)
    d = Pairs("residual")
    net = Net("ettin")
    # One labelled alternative and the strongest distinct competitor(s).
    # All documents and proposals were stored without using relevance metadata.
    positive = d.labels.argmax(1)
    mask = (d.labels.max(1) == 2) & (d.n >= count) & ((d.s[:, 0] - d.s[:, 1]) < 7)
    ids = np.flatnonzero(mask)
    rng.shuffle(ids)
    if iters:
        ids = ids[: iters * batch]
    col = np.argsort(np.where(d.labels[ids] == 2, -np.inf, -d.s[ids]), axis=1, kind="stable")[
        :, :count
    ]
    assert np.array_equal(col[:, 0], positive[ids])
    idx = 4 * ids[:, None] + col
    base = {
        k: v
        for k, v in net.w.items()
        if k.startswith("embeddings")
        or (k.startswith("layers.") and int(k.split(".")[1]) < net.layers - last)
    }
    weights = {k: v.astype(mx.float32) for k, v in net.w.items() if k not in base}
    print(
        "training",
        len(idx),
        "questions",
        sum(v.size for v in weights.values()),
        "parameters",
        flush=True,
    )
    opt = optim.AdamW(learning_rate=lr, weight_decay=0.01, bias_correction=True)
    scale = 64.0

    def loss(w, inp):
        net.w = {**base, **{k: v.astype(mx.float16) for k, v in w.items()}}
        logits = net.forward(inp, None, inp != net.pad).astype(mx.float32).reshape(-1, count)
        # Ignore the prior in the loss so the second reader learns complementary semantic signals.
        return scale * mx.mean(mx.logsumexp(logits, axis=1) - logits[:, 0])

    step = mx.value_and_grad(loss)
    rows = []
    t0 = time.perf_counter()
    total = math.ceil(len(idx) / batch)
    warm = min(100, max(2, int(total * 0.06)))
    for j in range(total):
        b = idx[j * batch : (j + 1) * batch]
        raw = d.batch(b, net.pad)
        value, grad = step(weights, mx.array(raw))
        grad, mag = optim.clip_grad_norm({k: g / scale for k, g in grad.items()}, 1.0)
        opt.learning_rate = (
            lr
            * min(1, (j + 1) / warm)
            * (0.12 + 0.88 * min(1.0, (total - j) / max(1, total - warm)))
        )
        weights = opt.apply_gradients(grad, weights)
        mx.eval(weights, opt.state, value, mag)
        v = value.item() / scale
        if not math.isfinite(v + mag.item()):
            raise ArithmeticError("Unstable gradients")
        rows.append(
            dict(
                step=j + 1,
                rows=len(b),
                tokens=int(np.sum(raw != net.pad)),
                width=raw.shape[1],
                loss=v,
                norm=mag.item(),
                elapsed=time.perf_counter() - t0,
            )
        )
        if j < 3 or (j + 1) % 100 == 0 or j + 1 == total:
            print(
                "step",
                j + 1,
                "of",
                total,
                "loss",
                round(np.mean([x["loss"] for x in rows[-100:]]), 4),
                "norm",
                round(mag.item(), 3),
                "elapsed",
                round(time.perf_counter() - t0, 2),
                flush=True,
            )
        if (j + 1) % 500 == 0 or j + 1 == total:
            mx.save_safetensors(
                str(CACHE / f"pair-{tag}.safetensors"),
                {k: v.astype(mx.float16) for k, v in weights.items()},
            )
            write(f"pair_train_{tag}", rows)


def model(tag):
    net = Net("ettin")
    if tag != "frozen":
        net.w.update(mx.load(str(CACHE / f"pair-{tag}.safetensors")))
    mx.eval(net.w)
    return net


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tasks", nargs="+")
    p.add_argument("--tag", default="fit")
    p.add_argument("--iters", default=0, type=int)
    p.add_argument("--last", default=4, type=int)
    p.add_argument("--batch", default=8, type=int)
    p.add_argument("--count", default=2, type=int)
    p.add_argument("--lr", default=3e-5, type=float)
    a = p.parse_args()
    for task in a.tasks:
        if task == "train":
            train(a.iters, a.count, a.last, a.lr, a.tag, a.batch)
        else:
            score(model(a.tag), task, a.tag)


if __name__ == "__main__":
    main()
