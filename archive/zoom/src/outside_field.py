"""Two incoming solutions for each of two scales, from immutable index and locator data."""

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from .outside_data import KINDS

RATES = (1 / 8, 1 / 8, 1 / 64, 1 / 64)
CHANNELS = 100


def channels(kind):
    if kind not in KINDS:
        raise ValueError("Check input ablation")
    return {"plain": 0, "local": CHANNELS}.get(kind, 5 * CHANNELS)


@dataclass
class Memory:
    code: mx.array
    hint: mx.array

    def __post_init__(self):
        if self.code.ndim != 2 or self.code.shape[1] != 96:
            raise ValueError("Expected 96 stored features")
        if self.hint.ndim != 2 or self.hint.shape[1] != 3:
            raise ValueError("Expected three question-dependent scores")


def vectors(d, h):
    # The last coordinate distinguishes a small average from an empty set.
    a = mx.fast.layer_norm(d.astype(mx.float32), None, None, 1e-5)
    b = mx.clip(h.astype(mx.float32) / 6, -3, 3)
    return mx.concatenate([a, b, mx.ones_like(b[:, :, :1])], axis=-1)


def incoming(v, hint, n, left, size, local, average):
    """Factor exterior contributions at the two cuts. No interior x exterior tensor."""
    pos = mx.arange(v.shape[1])[None, :]
    stop = left + size
    dl = left[:, None] - pos
    dr = pos - (stop - 1)[:, None]
    exterior = mx.stack([dl, dr, dl, dr], axis=1)
    valid = (exterior > 0) & (pos[:, None, :] < n[:, None, None])
    rate = mx.array([0.0] * 4 if average else RATES, dtype=mx.float32)[None, :, None]
    # The short trace sees all words. The long trace also uses the query forecast.
    emphasis = mx.clip(hint[:, :, :2].astype(mx.float32).max(-1) / 2, -4, 4)
    flat = mx.zeros_like(emphasis)
    mark = mx.stack([flat, flat, emphasis, emphasis], axis=1)
    factor = mx.exp(mx.where(valid, mark - rate * exterior, -1.0e4))
    weight = factor / (1 + factor.sum(axis=2, keepdims=True))
    traces = weight @ v
    to_right = size[:, None] - 1 - local
    distance = mx.stack([local, to_right, local, to_right], axis=1)
    damping = mx.exp(-rate * mx.maximum(distance, 0))
    return (damping.transpose(0, 2, 1)[:, :, :, None] * traces[:, None, :, :]).flatten(2)


def features(array, bank, kind, extent):
    """Return one correction vector per visible word, zero for all special tokens."""
    if channels(kind) == 0:
        return None
    ids, _, offset, size, left, n, doc, hint = array
    col = mx.arange(ids.shape[1])[None, :] - offset[:, None]
    ok = (col >= 0) & (col < size[:, None])
    inside = mx.where(ok, col + left[:, None], 0)
    if kind == "local":
        x = vectors(
            mx.take(bank.code, doc[:, None] + inside, axis=0),
            mx.take(bank.hint, hint[:, None] + inside, axis=0),
        )
    else:
        all_pos = mx.arange(extent)[None, :]
        source = mx.where(all_pos < n[:, None], all_pos, 0)
        h = mx.take(bank.hint, hint[:, None] + source, axis=0)
        v = vectors(mx.take(bank.code, doc[:, None] + source, axis=0), h)
        indices = mx.arange(ids.shape[0])[:, None] * extent + inside
        local = mx.take(v.flatten(0, 1), indices, axis=0)
        exterior = incoming(v, h, n, left, size, col, kind == "average")
        x = mx.concatenate([local, exterior], axis=-1)
    return mx.where(ok[:, :, None], x, 0.0)


def prepare(batch, bank, kind, dtype=mx.float16):
    ar = tuple(map(mx.array, batch.arrays()))
    ids, types, offset, size, left, n, *_ = ar
    width = (int(batch.n.max()) + 15) // 16 * 16
    f = features(ar, bank, kind, width)
    loc = mx.arange(ids.shape[1])[None, :] - offset[:, None]
    inside = (loc >= 0) & (loc < size[:, None])
    valid = mx.concatenate(
        [
            inside | (mx.arange(ids.shape[1])[None, :] == 0),
            (left > 0)[:, None],
            (left + size < n)[:, None],
        ],
        axis=1,
    )
    return (ids, types, inside, valid, None if f is None else f.astype(dtype))


def direct(batch, code, hint, average=False):
    """Independent literal sum at every observed position. Float64 and small test cases."""
    result = np.zeros((*batch.ids.shape, 5 * CHANNELS), "d")
    for row in range(len(batch.n)):
        a, b = batch.left[row], batch.left[row] + batch.size[row]
        n = batch.n[row]
        d = np.asarray(code[batch.doc[row] : batch.doc[row] + n], "d")
        h = np.asarray(hint[batch.signal[row] : batch.signal[row] + n], "d")
        z = d - d.mean(axis=1, keepdims=True)
        z /= np.sqrt((z * z).mean(axis=1, keepdims=True) + 1e-5)
        v = np.column_stack([z, np.clip(h / 6, -3, 3), np.ones(n)])
        for p in range(a, b):
            dest = result[row, batch.offset[row] + p - a].reshape(5, CHANNELS)
            dest[0] = v[p]
            for k, decay in enumerate(RATES):
                rate = 0 if average else decay
                j = np.arange(b, n) if k % 2 else np.arange(a)
                w = np.exp(np.clip(h[j, :2].max(axis=1) / 2, -4, 4)) if k >= 2 else np.ones(len(j))
                boundary = b - 1 if k % 2 else a
                base = 1 + np.sum(w * np.exp(-rate * abs(j - boundary)))
                dest[k + 1] = ((w * np.exp(-rate * abs(p - j))) @ v[j]) / base
    return result
