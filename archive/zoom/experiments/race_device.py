"""Independent MLX execution of the small reader, including both supervised adaptations."""

import argparse

import mlx.core as mx
import numpy as np

from src.net import Net

from .common import write
from .race_data import HOME, Volume
from .race_scores import path


def translated(name):
    for k, v in [("0.model.", ""), ("2.linear.", "d1."), ("3.norm.", "n1."), ("4.linear.", "d2.")]:
        if name.startswith(k):
            return v + name.removeprefix(k)
    raise ValueError(f"Unknown layer {name}")


def model(name):
    reader = Net("ettin", dtype=mx.float32 if mx.default_device() == mx.cpu else mx.float16)
    if name != "released-0":
        added = mx.load(str(HOME / f"{name}.safetensors"))
        for k, w in added.items():
            dest = translated(k)
            if dest not in reader.w or reader.w[dest].shape != w.shape:
                raise ValueError("Incompatible checkpoint")
            reader.w[dest] = w.astype(reader.dtype)
        if sum(w.size for w in added.values()) != 8928001:
            raise ValueError("Wrong number of trainable parameters")
        mx.eval(reader.w)
    return reader


def physical(reader, book, mask, batch=32):
    take = np.asarray(mask)
    if take.dtype != bool or take.shape != book.prices.shape:
        raise ValueError("Check review mask")
    out = np.full(take.shape, np.nan, "f")
    a, b = np.nonzero(mask)
    price = book.prices[a, b]
    queue = np.argsort(price, kind="stable")
    tokens = 0
    for start in range(0, len(queue), batch):
        ix = queue[start : start + batch]
        width = int((price[ix].max() + 7) // 8 * 8)
        x = np.full((len(ix), width), reader.pad, "i")
        for r, i in enumerate(ix):
            y = book.row(a[i], b[i])
            x[r, : len(y)] = y
        out[a[ix], b[ix]] = reader.predict(x)
        tokens += x.size
    if not np.array_equal(np.isfinite(out), take):
        raise ValueError("A request without payment")
    return out, tokens


def test(device, count, all_models=False):
    if device == "cpu":
        mx.set_default_device(mx.cpu)
    v = Volume(16)
    candidates = [
        "released-0",
        *(f"{tag}-{ep}" for ep in (1, 2, 3) for tag in ("direct", "survival")),
    ]
    indices = np.random.default_rng(2160).choice(v.n * 96, min(count, v.n * 96), replace=False)
    pairs = v.pairs()
    outputs = []
    for spec in candidates:
        file = path(spec, 16)
        if not file.exists():
            if all_models:
                raise ValueError("Missing validation results")
            continue
        reader = model(spec)
        with np.load(file) as h:
            if not np.array_equal(h["ids"], v.selected):
                raise ValueError("Wrong shortlist")
            expected = h["values"].ravel()[indices]
        y = reader.batch([pairs[i] for i in indices], n=32, limit=384)
        gap = np.abs(y - expected)
        item = dict(
            model=spec,
            n=len(y),
            mae=gap.mean(),
            maximum=gap.max(),
            drift=(y - expected).mean(),
            rank_correlation=np.corrcoef(y.argsort().argsort(), expected.argsort().argsort())[0, 1],
        )
        print(item, flush=True)
        if not np.isfinite(y).all() or gap.max() > (1.0e-3 if device == "cpu" else 0.25):
            raise ArithmeticError("Incompatible small reader")
        outputs.append(item)
    if all_models:
        write("race_device_" + device, outputs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=("gpu", "cpu"), default="cpu")
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--all", action="store_true")
    x = p.parse_args()
    test(x.device, x.n, x.all)
