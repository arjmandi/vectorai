"""Variable resolution on exact word coordinates of a book. No answer strings."""

import re
from dataclasses import dataclass
from math import ceil

import numpy as np

BLOCK = 96
HALO = 12
WIDTHS = (48, 112, 224)
WORD = re.compile(r"\S+")


def check(p, message="Inconsistent passage geometry"):
    if not p:
        raise ValueError(message)


def ranges(n, limit=BLOCK, halo=HALO):
    check(n > 0 and limit >= 1 and halo >= 0)
    m = ceil(n / limit)
    for i in range(m):
        u, v = i * n // m, (i + 1) * n // m
        yield u, v, max(0, u - halo), min(n, v + halo)


@dataclass
class Shelf:
    """All word addresses are absolute. Character positions are local to each passage."""

    chunks: list[str]
    ptr: np.ndarray
    begin: np.ndarray
    end: np.ndarray
    parent: np.ndarray
    left: np.ndarray
    right: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    first: np.ndarray

    @classmethod
    def build(cls, chunks):
        ptr = [0]
        bounds = []
        geo = []
        for j, t in enumerate(chunks):
            marks = np.fromiter((i for m in WORD.finditer(t) for i in m.span()), "i4").reshape(
                -1, 2
            )
            bounds.append(marks)
            for u, v, a, b in ranges(len(marks)):
                geo.append((j, ptr[-1] + u, ptr[-1] + v, ptr[-1] + a, ptr[-1] + b))
            ptr.append(ptr[-1] + len(marks))
        check(len(geo) > 0)
        parent, left, right, lo, hi = np.asarray(geo, "i4").T
        begin, end = np.vstack(bounds).T
        first = np.r_[0, 1 + np.flatnonzero(np.diff(parent))]
        check(len(first) == len(chunks) and np.all(right[:-1] == left[1:]))
        return cls(chunks, np.asarray(ptr, "i4"), begin, end, parent, left, right, lo, hi, first)

    @property
    def n(self):
        return len(self.begin)

    def cut(self, j, a, b):
        check(0 <= j < len(self.chunks) and self.ptr[j] <= a < b <= self.ptr[j + 1])
        return self.chunks[j][self.begin[a] : self.end[b - 1]]

    def local(self, i):
        check(0 <= i < len(self.lo))
        return self.cut(self.parent[i], self.lo[i], self.hi[i])

    def window(self, a, b):
        """Keep distinct physical runs. A match never crosses a break."""
        check(0 <= a < b <= self.n)
        j = int(self.ptr.searchsorted(a, "right") - 1)
        while a < b:
            v = min(self.ptr[j + 1], b)
            yield j, a, v, self.cut(j, a, v)
            j += 1
            a = v

    def aggregate(self, scores):
        check(scores.shape[-1] == len(self.left))
        return np.maximum.reduceat(scores, self.first, axis=-1)

    def locate(self, chunk, x):
        check(0 <= chunk < len(self.chunks) and 0 <= x < len(self.chunks[chunk]))
        off, stop = self.ptr[chunk : chunk + 2]
        return int(off + self.end[off:stop].searchsorted(x, side="right"))


def nested(slots, n, widths=WIDTHS):
    z = np.asarray(slots)
    w = np.asarray(widths)
    check(z.shape[-1] == len(w) and (w > 0).all() and (np.diff(w) > 0).all())
    check(z.dtype.kind in "iu" and np.all((z >= 0) & (z + w <= n)))
    return np.all((np.diff(z.astype("i8"), axis=-1) <= 0) & (np.diff(z + w, axis=-1) >= 0), axis=-1)


def center(position, n, widths=WIDTHS):
    """Integer or fractional word number, including the first word at zero."""
    p = np.asarray(position)
    w = np.asarray(widths)
    check(np.all((0 <= p) & (p < n)) and max(w) <= n)
    z = np.clip(np.floor(p[..., None] + 1 - w / 2).astype("i8"), 0, n - w)
    check(nested(z, n, widths).all())
    return z
