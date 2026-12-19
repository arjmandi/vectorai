"""MiniLM with a distribution over locations conditioned on alternative counts."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .data import CACHE
from .edge_data import digest
from .outside_model import BASE
from .pupil_data import SEED, STAGES, package
from .pupil_law import components
from .tally_data import divide, ordering
from .tally_model import Shape, architecture, attend, cast, norm, project, readout

SHAPE = Shape(384, 12, STAGES, 1e-12)
ALPHA = (0.12, 0.22, 1.0)
DROP = 0.1


def base():
    path = CACHE / "reader" / "model.safetensors"
    if digest(path) != BASE:
        raise ValueError("Check original student")
    state = {
        k.removeprefix("bert."): v
        for k, v in mx.load(str(path)).items()
        if not k.startswith("bert.pooler.")
    }
    w, frozen = architecture(state, SHAPE, SEED)
    if frozen.shape != (30522, 384):
        raise ValueError("Wrong student embedding table")
    mx.eval(w, frozen)
    return w, frozen


def legacy(body):
    """Reuse the frozen embedding table. Map the earlier PyTorch endpoint checkpoint."""
    names = {
        "positions": "embeddings.position_embeddings",
        "segment": "embeddings.token_type_embeddings",
        "norm": "embeddings.LayerNorm",
        "out": "qa_outputs",
    }
    for i in range(12):
        for short, long in [
            ("qkv", "attention.self.qkv"),
            ("out", "attention.output.dense"),
            ("first", "attention.output.LayerNorm"),
            ("up", "intermediate.dense"),
            ("down", "output.dense"),
            ("second", "output.LayerNorm"),
        ]:
            names[f"blocks.{i}.{short}"] = f"encoder.layer.{i}.{long}"
    w = {}
    for key, value in body.items():
        name, ending = key.rsplit(".", 1)
        if name not in names or ending not in ("weight", "bias"):
            raise ValueError("Unexpected parameter " + key)
        w[names[name] + "." + ending] = value.astype(mx.float32)
    return w


def forward(
    weights, frozen, rows, *, stop=12, dtype=mx.float16, key=None, shape=SHAPE, endpoints_only=False
):
    if (
        stop not in shape.stages
        or len(rows) != 10
        or (endpoints_only and (key is not None or stop != shape.stages[-1]))
    ):
        raise ValueError("Check input or exit")
    ids, visible = rows[:2]
    segment = rows[-1]
    if ids.shape != visible.shape or segment.shape != ids.shape:
        raise ValueError("Invalid pair layout")
    w = cast(weights, dtype)
    keys = iter(mx.random.split(key, 1 + 2 * stop + len(shape.stages))) if key is not None else None

    def drop(x):
        if keys is None:
            return x
        keep = mx.random.bernoulli(1 - DROP, x.shape, key=next(keys))
        return mx.where(keep, x * (1 / (1 - DROP)), 0.0).astype(x.dtype)

    mask = visible[:, None, None, :]
    x = (
        mx.take(frozen, ids, axis=0).astype(dtype)
        + w["embeddings.position_embeddings.weight"][: ids.shape[1]]
    )
    x = x + mx.take(w["embeddings.token_type_embeddings.weight"], segment, axis=0)
    x = drop(norm(w, x, "embeddings.LayerNorm", shape))
    out = []
    for i in range(stop):
        p = f"encoder.layer.{i}."
        qkv = project(w, x, p + "attention.self.qkv")
        a = project(w, attend(qkv, mask, shape), p + "attention.output.dense")
        x = norm(w, x + drop(a), p + "attention.output.LayerNorm", shape)
        h = nn.gelu(project(w, x, p + "intermediate.dense"))
        x = norm(w, x + drop(project(w, h, p + "output.dense")), p + "output.LayerNorm", shape)
        if (i + 1 in shape.stages) and not endpoints_only:
            out.append(readout(w, drop(x), rows[:-1], i + 1, shape))
    if endpoints_only:
        _, _, left, right, owner, _, valid = rows[:7]
        z = project(w, x.astype(mx.float32), "qa_outputs")
        a = mx.take(z[:, :, 0].reshape(-1), left)
        b = mx.take(z[:, :, 1].reshape(-1), right)
        s = mx.stack([a, b], -1) - mx.take(z[:, 0, :], owner, axis=0)
        return [(mx.where(valid[:, :, None], s, 0.0), mx.zeros((s.shape[0], 4)))]
    return out


def objective(weights, frozen, rows, teacher, kind, key, factor, *, shape=SHAPE, dtype=mx.float16):
    all_outputs = forward(
        weights, frozen, rows, dtype=dtype, shape=shape, key=key, stop=shape.stages[-1]
    )
    results = [components(scores, head, *rows[6:9], teacher, kind) for scores, head in all_outputs]
    total = sum(a * t[0].sum() for a, t in zip(ALPHA, results, strict=True))
    return factor * total, mx.stack([t[1].sum(0) for t in results])


def infer(w, frozen, inputs, *, limit=3072, stop=12, endpoints_only=False, dtype=mx.float16):
    order = [i for g in ordering(inputs) for i in g]
    ptr = np.r_[0, np.cumsum([len(x.owner) for x in inputs])]
    depth = 1 if endpoints_only else STAGES.index(stop) + 1
    scores = np.full((depth, ptr[-1], 2), np.nan, dtype="f")
    heads = np.full((depth, len(inputs), 4), np.nan, dtype="f")
    padded = 0
    for g in divide(inputs, order, limit):
        rows = package([inputs[i] for i in g])
        padded += rows[0].size
        out = forward(
            w,
            frozen,
            tuple(map(mx.array, rows)),
            stop=stop,
            dtype=dtype,
            endpoints_only=endpoints_only,
        )
        mx.eval(out)
        all_s = np.stack([np.asarray(x) for x, h in out])
        heads[:, g, :] = np.stack([np.asarray(h) for x, h in out])
        for j, i in enumerate(g):
            scores[:, ptr[i] : ptr[i + 1]] = all_s[:, j, : ptr[i + 1] - ptr[i]]
    if not (np.isfinite(heads).all() and np.isfinite(scores).all()):
        raise ArithmeticError("Missing or nonfinite observation")
    return ptr, scores, heads, padded
