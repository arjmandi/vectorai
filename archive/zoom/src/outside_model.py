"""MiniLM with a context correction, two exits and separate missing-side events."""

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .data import CACHE
from .edge_data import digest
from .outside_data import STAGES, TEMP
from .outside_field import channels
from .tally_model import TOKEN, attend, cast, norm, project

BASE = "240478c7251d5e55be35feb47177054b960259b9328af662ea3cee87ce9755a6"
SEED = 794013
AUX = 0.30
SOFT = 0.65
DROP = 0.05


@dataclass(frozen=True)
class Shape:
    dim: int = 384
    heads: int = 12
    stages: tuple = STAGES
    eps: float = 1e-12
    after: int = 3
    adapter: int = 96

    def __post_init__(self):
        if (
            self.heads <= 0
            or self.dim <= 0
            or self.dim % self.heads
            or len(self.stages) != 2
            or not (1 <= self.after < self.stages[0] < self.stages[1])
            or self.adapter <= 0
            or self.eps <= 0
        ):
            raise ValueError("Check transformer or context shape")


SHAPE = Shape()


def architecture(body, kind, shape=SHAPE):
    n = channels(kind)
    w = {
        k.removeprefix("bert."): v.astype(mx.float32)
        for k, v in body.items()
        if not k.endswith("position_ids") and not k.startswith("bert.pooler.")
    }
    frozen = w.pop(TOKEN)
    if (
        frozen.ndim != 2
        or frozen.shape[1] != shape.dim
        or w["qa_outputs.weight"].shape != (2, shape.dim)
    ):
        raise ValueError("Check lookup and QA head")
    for layer in range(shape.stages[-1]):
        p = f"encoder.layer.{layer}.attention.self."
        for suffix in (".weight", ".bias"):
            w[p + "qkv" + suffix] = mx.concatenate(
                [w.pop(p + t + suffix) for t in ("query", "key", "value")]
            )
    rng = np.random.default_rng(SEED)

    def fresh(name, inputs, outputs, scale):
        w[name + ".weight"] = mx.array(rng.normal(0, scale, size=(outputs, inputs)).astype("f"))
        w[name + ".bias"] = mx.zeros(outputs)

    for k in shape.stages:
        fresh(f"endpoint.side.{k}", shape.dim, 4, 0.02)
    fresh(f"endpoint.early.{shape.stages[0]}", shape.dim, 2, 0.02)
    if n:
        fresh("endpoint.exterior.input", n, shape.adapter, 0.03)
        fresh("endpoint.exterior.output", shape.adapter, shape.dim, 0.005)
    return w, frozen


def base(kind):
    path = CACHE / "reader" / "model.safetensors"
    if digest(path) != BASE:
        raise ValueError("Unexpected MiniLM checkpoint")
    weights, frozen = architecture(mx.load(str(path)), kind)
    if frozen.shape != (30522, SHAPE.dim):
        raise ValueError("Unexpected embedding table")
    mx.eval(weights, frozen)
    return weights, frozen


def storage(weights, dtype):
    w = cast(weights, dtype)
    for k in w:
        if k.startswith("endpoint.exterior."):
            w[k] = w[k].astype(dtype)
    return w


def readout(w, x, k, shape):
    y = x.astype(mx.float32)
    name = "qa_outputs" if k == shape.stages[-1] else f"endpoint.early.{k}"
    h = project(w, y, name)
    sides = project(w, y[:, 0], f"endpoint.side.{k}").reshape(-1, 2, 2)
    return mx.concatenate([h, sides], axis=1)


def forward(
    weights,
    frozen,
    frame,
    *,
    shape=SHAPE,
    dtype=mx.float16,
    key=None,
    stop=None,
    all_exits=True,
    resume=None,
):
    """Reuse an earlier state on a paid continuation. Inference has no dropout."""
    if stop is None:
        stop = shape.stages[-1]
    if stop not in shape.stages:
        raise ValueError("No such exit")
    if resume is not None and (key is not None or stop != shape.stages[-1]):
        raise ValueError("Continuation requires a second, deterministic exit")
    ids, types, inside, _, corrections = frame
    w = storage(weights, dtype)
    keys = iter(mx.random.split(key, 8 + 2 * stop)) if key is not None else None

    def drop(x):
        if keys is None:
            return x
        keep = mx.random.bernoulli(1 - DROP, x.shape, key=next(keys))
        return mx.where(keep, x * (1 / (1 - DROP)), 0.0).astype(x.dtype)

    mask = (ids != 0)[:, None, None, :]
    if resume is None:
        first = 0
        x = mx.take(frozen, ids, axis=0).astype(dtype)
        x = x + mx.take(w["embeddings.token_type_embeddings.weight"], types, axis=0)
        x = x + w["embeddings.position_embeddings.weight"][: ids.shape[1]]
        x = drop(norm(w, x, "embeddings.LayerNorm", shape))
    else:
        first = shape.stages[0]
        x = resume
        if x.shape != (*ids.shape, shape.dim):
            raise ValueError("State shape does not match crop")
    out = []
    for i in range(first, stop):
        p = f"encoder.layer.{i}."
        qkv = project(w, x, p + "attention.self.qkv")
        a = project(w, attend(qkv, mask, shape), p + "attention.output.dense")
        x = norm(w, x + drop(a), p + "attention.output.LayerNorm", shape)
        h = nn.gelu(project(w, x, p + "intermediate.dense"))
        x = norm(w, x + drop(project(w, h, p + "output.dense")), p + "output.LayerNorm", shape)
        if i + 1 == shape.after:
            if (corrections is None) != ("endpoint.exterior.input.weight" not in w):
                raise ValueError("Correction does not match weights")
            if corrections is not None:
                h = nn.gelu(project(w, corrections.astype(dtype), "endpoint.exterior.input"))
                adj = drop(project(w, drop(h), "endpoint.exterior.output"))
                x = x + mx.where(inside[:, :, None], adj, 0.0).astype(dtype)
        if i + 1 == stop or (all_exits and i + 1 in shape.stages):
            out.append(readout(w, drop(x), i + 1, shape))
    return out, x


def components(scores, valid, target, label, aligned):
    """Loss per pair. Endpoint distributions include null and both omitted sides."""
    logit = mx.where(valid[:, :, None], scores, -1.0e4)
    soft = logit / TEMP
    lp = soft - mx.logsumexp(soft, axis=1, keepdims=True)
    kl = (target * (mx.log(mx.maximum(target, 1e-30)) - lp)).sum(1).mean(1)
    actual = mx.take_along_axis(logit, label[:, None, :], axis=1).squeeze(1)
    hard = (mx.logsumexp(logit, axis=1) - actual).mean(1)
    fraction = (1 - SOFT) * aligned
    loss = fraction * hard + (1 - fraction) * TEMP**2 * kl
    return mx.stack([loss, hard * aligned, kl], axis=1)


def objective(weights, frozen, frame, targets, key, scale, *, shape=SHAPE, dtype=mx.float16):
    estimates, _ = forward(weights, frozen, frame, key=key, shape=shape, dtype=dtype)
    measures = mx.stack([components(h, frame[3], *targets).sum(axis=0) for h in estimates])
    return (measures[-1, 0] + AUX * measures[0, 0]) * scale, measures
