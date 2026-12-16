"""One question, the 512 static nominees, and four parts of the visible request."""

from dataclasses import dataclass

import numpy as np

from .data import CACHE
from .last_live import Full
from .native import extension
from .vertex_data import D, N

HOME = CACHE / "roles"
WRITERS = ("static", "vector", "faces", "original")
LAYERS = ("mean", "local", "relative")
KEYS = ("baseline", "refit", *(f"{w}_{k}" for w in WRITERS for k in LAYERS))
M = 512
H = 4
POSITION = (np.arange(H) + 0.5) / H


def focus(z):
    if (
        z.shape != (N,)
        or z.dtype.kind not in "ui"
        or np.any(z < 0)
        or np.any(z >= 30522)
        or z[0] != 101
        or z[1] != 1
        or not np.any(z == 102)
    ):
        raise ValueError("Check question markers")
    end = N - 1 - int(np.argmax((z == 102)[::-1]))
    if end < 2 or np.any(z[end + 1 :] != 103):
        raise ValueError("Check masked positions")
    ids = np.arange(2, end) if end > 2 else np.array([1])
    center = (np.arange(len(ids)) + 0.5) / len(ids)
    kernel = np.exp(-32.0 * (center[None, :] - POSITION[:, None]) ** 2)
    return ids, (kernel / kernel.sum(1, keepdims=True)).astype("f")


def center(x):
    return np.clip(
        (x - x.mean(1, keepdims=True)) / np.maximum(0.008, x.std(1, keepdims=True)), -4.0, 6.0
    )


def five(x):
    return [x.mean(0), x.std(0), x.max(0), x.min(0), np.mean(np.maximum(x, 0.0) ** 2, axis=0)]


def separate(x):
    top = x.max(0)
    return [x[0], x[-1], top, x.min(0), top - x.min(0), np.abs(x[0] - x[-1])]


@dataclass
class Features:
    mean: np.ndarray
    local: np.ndarray
    relative: np.ndarray
    role: np.ndarray

    def layer(self, key):
        if key not in LAYERS:
            raise ValueError("Check feature level")
        parts = [self.mean, self.local, self.relative][: LAYERS.index(key) + 1]
        return np.hstack(parts)


def summarize(tokens, fields):
    """The content features ignore padding. The ordinary comparator scores all 32."""
    if (
        fields.ndim != 3
        or fields.shape[:2] != (5, N)
        or fields.dtype != np.float32
        or not np.isfinite(fields).all()
        or fields.shape[-1] < 1
        or fields.shape[-1] > M
    ):
        raise ValueError("Check observations")
    which, basis = focus(tokens)
    raw = fields[0]
    value, gap, avg, sd, at = fields[:, which, :]
    mark = np.ones(N, bool)
    mark[which] = False
    special = raw[mark].mean(0)
    movement = np.abs(at[1:] - at[:-1]) if len(which) > 1 else np.zeros_like(at)
    local = [
        *five(value),
        *five(value - avg),
        value[0],
        value[-1],
        raw[0],
        raw[1],
        special,
        value.mean(0) - special,
        gap.mean(0),
        gap.max(0),
        gap.std(0),
        avg.mean(0),
        sd.mean(0),
        at.std(0),
        at.min(0),
        at.max(0),
        movement.mean(0),
        movement.min(0),
        np.mean(movement < 1e-8, axis=0),
        *separate(basis @ value),
    ]
    z = center(value)
    relative = center(value - avg)
    best = z.max(1, keepdims=True)
    miss = z - best
    prob = np.exp(2.0 * miss)
    prob /= prob.sum(1, keepdims=True)
    vote = basis @ z
    comp = [
        *five(z),
        *five(relative),
        *five(center(gap)),
        *separate(vote),
        *separate(basis @ relative),
        np.mean(prob, axis=0),
        np.max(prob, axis=0),
        np.mean(miss * miss, axis=0),
        np.mean(miss == 0, axis=0),
        np.mean(miss >= -0.5, axis=0),
        np.mean(z >= 1, axis=0),
        np.mean(z >= 2, axis=0),
        np.mean(z >= 3, axis=0),
        np.mean(np.maximum(0, z[:-1] * z[1:]), axis=0) if len(z) > 1 else np.zeros_like(z[0]),
    ]
    return Features(
        raw.mean(0, dtype=np.float64).astype("f")[:, None],
        np.column_stack(local).astype("f"),
        np.column_stack(comp).astype("f"),
        vote.T.copy(),
    )


class Reader:
    def __init__(self, x, p):
        self.book = Full(x, p)
        self.op = extension("role")

    def probe(self, ids, q, tokens):
        if (
            ids.shape != (M,)
            or ids.dtype.kind not in "iu"
            or len(np.unique(ids)) != M
            or ids.min() < 0
            or ids.max() >= self.book.groups
            or q.shape != (N, D)
            or q.dtype != np.float32
            or not np.isfinite(q).all()
        ):
            raise ValueError("Check positions or input")
        sub, p = self.book.ops.gather(self.book.doc, self.book.ptr, np.ascontiguousarray(ids, "i"))
        z = q @ sub.T
        return summarize(tokens, self.op.measure(z, p))


def combine(base, extra):
    if (
        base.ndim != 2
        or len(base) != len(extra)
        or base.shape[1] != 90
        or extra.ndim != 2
        or not np.isfinite(base).all()
        or not np.isfinite(extra).all()
    ):
        raise ValueError("Invalid feature matrix")
    return np.ascontiguousarray(np.hstack((base, extra)), dtype="f")
