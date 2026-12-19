"""Exact integer row maps between dense and rectangular layers."""

from dataclasses import dataclass

import numpy as np

from .rowan import check
from .sequoia import Stage, shape

BATCH = 32
ALIGN = 8
F = 7 / 16
MODES = ("original", "adapted", "original_flat", "same", "same_flat", "sort", "sort_flat")
CONTROL = MODES[:3]
FILTERED = MODES[3:]


def blocks():
    second = MODES[3:] + MODES[:3]
    return (MODES, MODES[::-1], second, second[::-1])


def rounded(x):
    return ALIGN * ((int(x) + ALIGN - 1) // ALIGN)


def order(widths, dynamic, b=BATCH):
    base = np.argsort(widths[:, 0], kind="stable")
    if not dynamic:
        return (shape(base, len(base), b),) * 2
    v = rounded_widths(widths)
    return tuple(shape(np.lexsort((v[:, i], v[:, i + 1])), len(v), b) for i in range(2))


def rounded_widths(n):
    return ((n + ALIGN - 1) // ALIGN) * ALIGN


def arithmetic(widths, pair, compact, b=BATCH):
    return sum(
        Stage(widths[:, i : i + 2], i, ALIGN, compact).work(group.ravel(), b)
        for i, group in enumerate(pair)
    )


def starts(sequence, groups):
    take = shape(groups.ravel(), len(sequence), groups.shape[1]).ravel()
    out = np.empty_like(take, dtype="i")
    out[take] = np.cumsum(sequence[take]) - sequence[take]
    return out


@dataclass(frozen=True)
class Rows:
    length: np.ndarray
    valid: np.ndarray
    offsets: np.ndarray
    index: np.ndarray
    compact: np.ndarray
    pos: np.ndarray

    @classmethod
    def make(cls, n):
        check(n.ndim == 1 and n.dtype.kind in "iu" and 0 < n.min() and n.max() <= 384)
        cols = np.arange(rounded(n.max()), dtype="i")
        valid = cols < n[:, None]
        ptr = np.cumsum(n, dtype="i") - n.astype("i")
        index = np.where(valid, ptr[:, None] + cols, 0).astype("i")
        real = np.flatnonzero(valid).astype("i")
        pos = (real % len(cols)).astype("i")
        return cls(n, valid, ptr, index, real, pos)

    def cut(self, points, outgoing):
        # Flattened incoming row number of each surviving query, by request.
        cols = points[:, : outgoing.valid.shape[1]][outgoing.valid]
        return cols.astype("i") + np.repeat(self.offsets, outgoing.length)

    def link(self, start):
        return np.repeat(start, self.length).astype("i") + self.pos


def pick(widths, ix, depth):
    return tuple(Rows.make(widths[ix, k]) for k in (depth, depth + 1))


def surviving(path, ix, depth):
    return (path.early if depth == 0 else path.gather)[ix]


def scatter(pack, ix, path, values, compact):
    if path is None:
        if compact:
            rows = Rows.make(pack.bill[ix])
            i = np.repeat(ix, rows.length)
            return (i, rows.pos), values
        return (ix, slice(None, values.shape[1])), values
    width = rounded(path.final[ix].sum(1).max())
    available = path.final[ix, :width]
    a, b = np.nonzero(available)
    return (ix[a], path.late[ix[a], b]), values if compact else values[a, b]
