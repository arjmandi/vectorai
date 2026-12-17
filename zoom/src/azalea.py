"""Word addresses and inputs for the question-specific attention experiment."""

from dataclasses import dataclass

import numpy as np

STEPS = 8
SIGNALS = ("reply_modern", "reply_cross", "reply_margin", "reply_raw", "local_mix")
COMPONENTS = ("cls", "query", "inbound", "to_query", "slope", "variation")
PROJECT = 64


def shortlist(d, k=STEPS):
    scores = np.asarray([d[v] for v in SIGNALS], dtype="d")
    if scores.ndim != 3 or not 1 <= k <= scores.shape[-1] or not np.isfinite(scores).all():
        raise ValueError("Invalid frozen passage signals")
    order = np.argsort(-scores, axis=-1, kind="stable")
    rank = np.argsort(order, axis=-1)
    return np.argsort(-(1 / (rank + 5.0)).sum(0), axis=-1, kind="stable")[:, :k]


def projection(width, k=PROJECT):
    """Fixed label-free direct representation of ordinary hidden states."""
    if width < k or k < 1:
        raise ValueError("Projection width")
    # Random signed sums avoid platform-dependent orientations of spectral axes.
    signs = np.random.default_rng(5687).integers(0, 2, (width, k), dtype="i1") * 2 - 1
    return (signs / np.sqrt(width)).astype("f")


@dataclass(frozen=True)
class Owner:
    positions: np.ndarray
    word: np.ndarray
    spaces: int
    shared: int

    @classmethod
    def from_call(cls, shelf, c):
        pos = np.flatnonzero([v == 1 for v in c.encoding.sequence_ids])
        if not len(pos) or c.left >= c.right:
            raise ValueError("Empty region")
        cuts = np.asarray(c.encoding.offsets, dtype=int)[pos]
        u, v = cuts.T + shelf.begin[c.left]
        if (v < u).any() or (u < shelf.begin[c.left]).any() or (v > shelf.end[c.right - 1]).any():
            raise ValueError("Invalid tokenizer offsets")
        first = shelf.end[c.left : c.right].searchsorted(u, side="right")
        last = shelf.begin[c.left : c.right].searchsorted(v, side="left")
        # A standalone separator belongs to the word that follows it. A key
        # spanning two words is indivisible. Assign it to the first and flag it.
        width = c.right - c.left
        first = first.clip(0, width - 1)
        if not np.array_equal(np.unique(first), np.arange(width)) or np.any(np.diff(first) < 0):
            raise ArithmeticError("Some words have no unique attention key")
        return cls(pos, first, int((last <= first).sum()), int((last > first + 1).sum()))

    def reduce(self, values, states, dtype="<f2"):
        """Sum inbound and derivative signals. Average outbound and feature channels."""
        ix = self.positions
        _, begin, counts = np.unique(self.word, return_index=True, return_counts=True)
        a = np.add.reduceat(values[ix], begin, axis=0, dtype="d")
        a[..., 3] /= counts[:, None, None]
        u = np.add.reduceat(states[ix], begin, axis=0, dtype="d") / counts[:, None]
        raw = np.c_[a.reshape(len(begin), -1), u]
        if not np.isfinite(raw).all() or np.abs(raw).max() >= 65000:
            raise ArithmeticError("Check word outputs")
        return raw.astype(dtype)


def encode(calls, pad):
    n = max(c.length for c in calls)
    ids = np.full((len(calls), n), pad, dtype="i8")
    keep = np.zeros(ids.shape, bool)
    query = keep.copy()
    for i, c in enumerate(calls):
        ids[i, : c.length] = c.encoding.ids
        keep[i, : c.length] = True
        query[i, : c.length] = [v == 0 for v in c.encoding.sequence_ids]
    if np.any(~query.any(1)):
        raise ValueError("No visible question")
    return ids, keep, query


def channels(raw, depth=10, heads=6):
    if raw.shape[-1] != depth * heads * len(COMPONENTS) + PROJECT:
        raise ValueError("Field feature width changed")
    x = raw[..., :-PROJECT].reshape(*raw.shape[:-1], depth, heads, len(COMPONENTS))
    return x[..., :4], raw[..., -PROJECT:], x[..., 4:]
