"""Training-only calibration of a literal controlled-language output head."""

import json

import mlx.core as mx
import numpy as np
from common import OUTPUT, TASKS, digest, save_json, verify
from hidden import trajectory_path
from network import initial_adam, python_params
from optimize import adam
from stories import text

from .learner import HOME, tensor
from .words import codes, predict

DEST = HOME / "words.npz"
INFO = OUTPUT / "machine-words.json"
SEED = 87142
UPDATES = 4000


def source():
    hashes = json.loads((OUTPUT / "states-train.json").read_text())
    y = np.concatenate(
        [np.load(verify(trajectory_path(t, "train"), hashes[str(t)]["sha256"])) for t in TASKS]
    )
    doc = sum((text(t, "train") for t in TASKS), [])
    lines, idx = np.unique(doc, return_index=True)
    return y[idx], lines


def vocabulary(lines):
    vocab = np.asarray([""] + sorted({w for s in lines for w in s.split()}))
    width = max(len(s.split()) for s in lines)
    ids = codes(lines, {"vocab": vocab, "offsets": np.arange(width + 1)})
    slots = [np.unique(ids[:, j]) for j in range(width)]
    offsets = np.cumsum([0] + [len(s) for s in slots])
    targets = np.stack([np.searchsorted(s, ids[:, j]) for j, s in enumerate(slots)], axis=1)
    return {"vocab": vocab, "offsets": offsets, "values": np.concatenate(slots)}, targets


def fit():
    x, lines = source()
    table, targets = vocabulary(lines)
    truth = codes(lines, table)
    edges = list(map(int, table["offsets"]))
    x_mx, y_mx = mx.array(x, mx.float32), mx.array(targets, mx.int32)
    rng = np.random.default_rng(SEED)

    def initialize(a, b):
        return rng.standard_normal((a, b)) / np.sqrt(a)

    params = tensor(
        {
            "w1": initialize(24, 192),
            "b1": np.zeros(192),
            "w2": initialize(192, edges[-1]),
            "b2": np.zeros(edges[-1]),
        }
    )

    def objective(w, z, y):
        logits = mx.tanh(z @ w["w1"] + w["b1"]) @ w["w2"] + w["b2"]
        total = 0.0
        for j, (start, stop) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
            scores = logits[:, start:stop]
            total += mx.mean(
                mx.logsumexp(scores, axis=1)
                - mx.take_along_axis(scores, y[:, j : j + 1], axis=1)[:, 0]
            )
        return total / (len(edges) - 1)

    opt = adam(objective)
    state = initial_adam(params)
    trace = []
    for i in range(1, UPDATES + 1):
        lr = (
            0.012
            * (0.55 + 0.45 * np.cos(np.pi * i / UPDATES))
            * np.sqrt(1 - 0.999**i)
            / (1 - 0.9**i)
        )
        state, value = opt(state, x_mx, y_mx, mx.array(lr, mx.float32))
        mx.eval(state, value)
        if i % 500 == 0:
            w = {k: v.astype("<f4") for k, v in python_params(state[0]).items()}
            pred = predict(x, {**table, **w})
            matches = int((pred == truth).all(axis=1).sum())
            trace.append({"step": i, "loss": float(value), "matches": matches})
            print(i, round(float(value), 5), matches, len(x), flush=True)
    HOME.mkdir(exist_ok=True, parents=True)
    np.savez(DEST, **table, **w)
    save_json(
        INFO,
        {
            "types": len(x),
            "slots": len(edges) - 1,
            "vocab": len(table["vocab"]),
            "bytes": DEST.stat().st_size,
            "sha256": digest(DEST),
            "trace": trace,
            "seed": SEED,
        },
    )


if __name__ == "__main__":
    fit()
