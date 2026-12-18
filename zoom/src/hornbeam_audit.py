"""Independent checks for one update, using NumPy at double precision."""

import numpy as np

from .aspen import WIDTH
from .rowan import check
from .rowan_data import Stream


def reference(qkv, kv, patch, heads, masked=False):
    """Expand only visible entries. Never multiply a hidden value by a softmax weight."""
    check(heads > 0 and WIDTH % heads == 0)
    d = WIDTH // heads
    x = np.asarray(qkv, float)
    other = np.asarray(kv, float)
    b, w = patch.live.shape
    check(x.shape == (b, w, 3 * WIDTH) and other.shape == (*patch.removed.shape, 2 * WIDTH))
    out = np.empty((b, w, WIDTH))
    for j in range(b):
        ix = patch.index[j, patch.available[j]]
        if masked:
            ix = ix[ix < w]
        check(len(ix) and len(ix) == len(set(ix)))
        query = x[j, :, :WIDTH]
        bank = np.concatenate((x[j, :, WIDTH:], other[j]), axis=0)
        keys, values = np.split(bank[ix], 2, axis=1)
        for h in range(heads):
            u = slice(h * d, h * d + d)
            score = query[:, u] @ keys[:, u].T / np.sqrt(d)
            p = np.exp(score - score.max(axis=1, keepdims=True))
            out[j, :, u] = (p / p.sum(axis=1, keepdims=True)) @ values[:, u]
    check(np.isfinite(out).all())
    return out


def collection(stream, docs, pilot):
    """The pilot alone uses a smaller document bank with the identical token addresses."""
    check(len(docs) and min(docs) >= 0 and max(docs) < len(stream.ptr) - 1)
    if not pilot:
        return stream, np.asarray(docs)
    rows, inv = np.unique(docs, return_inverse=True)
    offsets = stream.ptr
    n = offsets[rows + 1] - offsets[rows]
    take = np.concatenate([np.arange(offsets[k], offsets[k + 1]) for k in rows])
    out = Stream(stream.ids[take], np.r_[0, n.cumsum()], stream.slots[take])
    check(np.array_equal(rows[inv], docs) and len(out.ptr) == len(rows) + 1)
    return out, inv


def largest(x, y):
    a, b = np.asarray(x), np.asarray(y)
    check(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all())
    return float(np.max(np.abs(a.astype(float) - b)))
