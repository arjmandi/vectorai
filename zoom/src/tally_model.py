"""Trainable RoBERTa with a global count and a local interval field at each exit."""

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .tally_data import BASE, STAGES, verify_base
from .tally_law import criterion, losses

SEED = 272793
ALPHA = (0.12, 0.22, 1.0)
TOKEN = "embeddings.word_embeddings.weight"


@dataclass(frozen=True)
class Shape:
    dim: int = 768
    heads: int = 12
    stages: tuple = STAGES
    eps: float = 1e-5

    def __post_init__(self):
        if (
            self.heads < 1
            or self.dim < 1
            or self.dim % self.heads
            or len(self.stages) != len(ALPHA)
            or tuple(sorted(set(self.stages))) != self.stages
            or self.stages[0] < 1
        ):
            raise ValueError("Check encoder shape")


def architecture(body, shape=Shape(), seed=SEED):
    """Combine the three attention matrices. Keep the token embedding outside Adam."""
    w = {
        k.removeprefix("roberta."): v.astype(mx.float32)
        for k, v in body.items()
        if not k.endswith("position_ids")
    }
    frozen = w.pop(TOKEN)
    if (
        frozen.ndim != 2
        or frozen.shape[1] != shape.dim
        or w["qa_outputs.weight"].shape != (2, shape.dim)
    ):
        raise ValueError("Wrong pretrained architecture")
    for i in range(shape.stages[-1]):
        p = f"encoder.layer.{i}.attention.self."
        for part in (".weight", ".bias"):
            w[p + "qkv" + part] = mx.concatenate(
                [w.pop(p + t + part) for t in ("query", "key", "value")]
            )
    rng = np.random.default_rng(seed)

    def create(head, n):
        w[head + ".weight"] = mx.array(rng.normal(0, 0.02, size=(n, shape.dim)).astype("f"))
        w[head + ".bias"] = mx.zeros(n)

    for k in shape.stages:
        create(f"count.{k}", 4)
        if k != shape.stages[-1]:
            create(f"endpoint.{k}", 2)
    return w, frozen


def base():
    verify_base()
    body = mx.load(str(BASE / "model.safetensors"))
    if len(body) != 200 or body["roberta." + TOKEN].shape != (50265, 768):
        raise ValueError("Check pinned reader")
    w, frozen = architecture(body)
    mx.eval(w, frozen)
    return w, frozen


def arrays(rows):
    return tuple(map(mx.array, rows.arrays()))


def cast(weights, dtype):
    return {
        name: v.astype(
            mx.float32 if name.startswith(("qa_outputs.", "endpoint.", "count.")) else dtype
        )
        for name, v in weights.items()
    }


def project(w, x, name):
    return mx.addmm(w[name + ".bias"], x, w[name + ".weight"].T)


def norm(w, x, name, shape):
    return mx.fast.layer_norm(x, w[name + ".weight"], w[name + ".bias"], shape.eps)


def attend(a, mask, shape):
    b, t, _ = a.shape
    d = shape.dim // shape.heads
    q, k, v = [
        u.reshape(b, t, shape.heads, d).transpose(0, 2, 1, 3) for u in mx.split(a, 3, axis=-1)
    ]
    y = mx.fast.scaled_dot_product_attention(q, k, v, scale=d**-0.5, mask=mask)
    return y.transpose(0, 2, 1, 3).reshape(b, t, shape.dim)


def readout(w, x, rows, k, shape):
    _, _, left, right, owner, pooled, valid, _, _ = rows
    is_final = k == shape.stages[-1]
    y = x.astype(mx.float32)
    key = "qa_outputs" if is_final else f"endpoint.{k}"
    u = project(w, y, key)
    a = mx.take(u[:, :, 0].reshape(-1), left)
    b = mx.take(u[:, :, 1].reshape(-1), right)
    scores = mx.stack([a, b], -1) - mx.take(u[:, 0, :], owner, axis=0)
    if not is_final:
        # Keep a nearly flat initial field from assigning exponentially many answers.
        scores = scores - mx.log(valid.sum(1).astype(mx.float32))[:, None, None]
    return mx.where(valid[:, :, None], scores, 0.0), project(w, pooled @ y[:, 0, :], f"count.{k}")


def forward(weights, frozen, rows, *, dtype=mx.float16, shape=Shape(), key=None, stop=None):
    if stop is None:
        stop = shape.stages[-1]
    if stop not in shape.stages:
        raise ValueError("An exit must be trained")
    w = cast(weights, dtype)
    keys = iter(mx.random.split(key, 1 + 2 * stop + len(shape.stages))) if key is not None else None

    def drop(x):
        if keys is None:
            return x
        keep = mx.random.bernoulli(0.90, x.shape, key=next(keys))
        return mx.where(keep, x * (1 / 0.90), 0.0).astype(x.dtype)

    ids, visible = rows[:2]
    mask = visible[:, None, None, :]
    x = mx.take(frozen, ids, axis=0).astype(dtype) + w["embeddings.token_type_embeddings.weight"][0]
    x = x + w["embeddings.position_embeddings.weight"][2 : 2 + ids.shape[1]]
    x = drop(norm(w, x, "embeddings.LayerNorm", shape))
    out = []
    for i in range(stop):
        p = f"encoder.layer.{i}."
        qkv = project(w, x, p + "attention.self.qkv")
        a = project(w, attend(qkv, mask, shape), p + "attention.output.dense")
        x = norm(w, x + drop(a), p + "attention.output.LayerNorm", shape)
        h = nn.gelu(project(w, x, p + "intermediate.dense"))
        x = norm(w, x + drop(project(w, h, p + "output.dense")), p + "output.LayerNorm", shape)
        if i + 1 in shape.stages:
            out.append(readout(w, drop(x), rows, i + 1, shape))
    return out


def objective(weights, frozen, rows, key, factor, *, dtype=mx.float16, shape=Shape()):
    predictions = forward(weights, frozen, rows, dtype=dtype, shape=shape, key=key)
    valid, marked, count = rows[-3:]
    terms = [losses(x, h, valid, marked, count) for x, h in predictions]
    total = sum(weight * criterion(t, count).sum() for weight, t in zip(ALPHA, terms, strict=True))
    return total * factor, mx.stack([t.sum(0) for t in terms])
