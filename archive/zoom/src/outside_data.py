"""Coordinates for short QA inputs. The service side has no access to answers."""

from dataclasses import dataclass

import numpy as np

from .data import CACHE
from .native import extension
from .windows import Windows

HOME = CACHE / "outside"
FIT = ("fit", "spare", "extra", "stress")
WIDTHS = (32, 48, 64, 96)
TEMP = 2.0
STAGES = (7, 12)
KINDS = ("plain", "local", "average", "decay")


def pointer(lengths):
    v = np.asarray(lengths)
    if v.ndim != 1 or not v.size or v.dtype.kind not in "iu" or v.min() < 1:
        raise ValueError("Check ragged lengths")
    return np.r_[0, v.cumsum(dtype="int64")]


@dataclass
class Text:
    token: np.ndarray
    ptr: np.ndarray

    def __post_init__(self):
        if (
            self.token.ndim != 1
            or self.token.dtype.kind not in "iu"
            or self.ptr.ndim != 1
            or self.ptr.dtype.kind not in "iu"
            or len(self.ptr) < 2
            or self.ptr[0] != 0
            or self.ptr[-1] != len(self.token)
            or np.any(self.ptr[1:] <= self.ptr[:-1])
        ):
            raise ValueError("Check token addresses")

    def lengths(self, at):
        return self.ptr[at + 1] - self.ptr[at]


@dataclass
class Batch:
    ids: np.ndarray
    types: np.ndarray
    offset: np.ndarray
    size: np.ndarray
    left: np.ndarray
    n: np.ndarray
    doc: np.ndarray
    signal: np.ndarray

    def arrays(self):
        return (
            self.ids,
            self.types,
            *[
                x.astype("i")
                for x in (self.offset, self.size, self.left, self.n, self.doc, self.signal)
            ],
        )

    @property
    def column(self):
        return np.arange(self.ids.shape[1])[None, :] - self.offset[:, None]

    @property
    def visible(self):
        x = self.column
        return (x >= 0) & (x < self.size[:, None])

    def regions(self, rank):
        return np.column_stack(
            [np.arange(len(rank)), self.offset, self.offset + self.size, rank, self.left]
        ).astype("i")


@dataclass
class Frame:
    q: Text
    d: Text
    i: np.ndarray
    j: np.ndarray
    ptr: np.ndarray

    def __post_init__(self):
        if (
            self.i.ndim != 1
            or not len(self.i)
            or self.i.shape != self.j.shape
            or self.i.dtype.kind not in "iu"
            or self.j.dtype.kind not in "iu"
            or self.i.min() < 0
            or self.j.min() < 0
            or self.i.max() >= len(self.q.ptr) - 1
            or self.j.max() >= len(self.d.ptr) - 1
            or len(self.ptr) != len(self.i) + 1
            or self.ptr[0] != 0
            or not np.array_equal(np.diff(self.ptr), self.d.lengths(self.j))
        ):
            raise ValueError("Check passage pairs")

    def dimensions(self, take, cap):
        i, j = self.i[take], self.j[take]
        n, m = self.q.lengths(i), self.d.lengths(j)
        width = np.minimum(np.minimum(m, 381 - n), cap)
        if np.any(width < 1) or width.dtype.kind not in "iu":
            raise ValueError("Empty or invalid crop")
        return n, m, width

    def pack(self, take, start, cap):
        """BERT positions restart after cropping, source positions do not."""
        if take.ndim != 1 or not len(take) or take.dtype.kind not in "iu" or take.min() < 0:
            raise ValueError("Malformed order")
        n, m, width = self.dimensions(take, cap)
        if (
            n.shape != start.shape
            or n.shape != width.shape
            or start.dtype.kind not in "iu"
            or np.any((start < 0) | (start > m - width))
        ):
            raise ValueError("Crop left the source")
        first, last = n + 2, n + 2 + width
        pos = np.arange((int(last.max()) + 8) // 8 * 8)[None, :]
        local = pos - first[:, None]
        query = (pos > 0) & (pos <= n[:, None])
        source = (local >= 0) & (pos < last[:, None])
        qi = self.q.ptr[self.i[take]]
        di = self.d.ptr[self.j[take]]
        ids = np.where(pos == 0, 101, np.where(pos <= last[:, None], 102, 0)).astype("i")
        ids[query] = self.q.token[(qi[:, None] + pos - 1)[query]]
        ids[source] = self.d.token[((di + start)[:, None] + local)[source]]
        types = ((local >= 0) & (pos <= last[:, None])).astype("i")
        return Batch(ids, types, first, width, start, m, di, self.ptr[take])


def crop(logits, width):
    """Same two-shoulder distribution as the original service. Revisit ties in double."""
    if width >= len(logits):
        return 0
    start = extension("short_window").start(logits, int(width))
    if start < 0:
        return Windows.posterior(logits, temp=1.7).best(width, 10, 1.0).start
    return start


def placement(frame, logits, cap=WIDTHS):
    n = len(frame.i)
    if logits.shape != (frame.ptr[-1], 3) or not np.isfinite(logits).all():
        raise ValueError("Address array does not cover every pair")
    result = np.empty((n, len(cap)), "i")
    for col, w in enumerate(cap):
        widths = frame.dimensions(np.arange(n), w)[2]
        for k, size in enumerate(widths):
            result[k, col] = crop(logits[frame.ptr[k] : frame.ptr[k + 1]], int(size))
    return result


def gold(truth, bounds, slots, ptr):
    """First annotated interval, token endpoints inclusive. Unaligned is marked -1."""
    out = np.full((len(truth), 2), -1, "i")
    for i, d in enumerate(truth):
        row = slots[ptr[d] : ptr[d + 1]]
        a, b = bounds[i, 0]
        if a < 0 or b <= a:
            continue
        take = np.flatnonzero((row[:, 0] < b) & (row[:, 1] > a))
        if take.size and row[take[0], 0] <= a and row[take[-1], 1] >= b:
            out[i] = take[[0, -1]]
    return out


@dataclass
class Targets:
    """The first entry of each segment is null. A missing teacher tail carries zero mass."""

    ptr: np.ndarray
    mass: np.ndarray
    labels: np.ndarray
    valid: np.ndarray

    @classmethod
    def build(cls, ptr, logits, labels, valid):
        n = len(ptr) - 1
        if (
            logits.shape != (ptr[-1], 2)
            or labels.shape != (n, 2)
            or valid.shape != (n,)
            or ptr[0] != 0
            or np.min(np.diff(ptr)) < 2
            or not np.isfinite(logits).all()
            or np.any((labels[:, 0] < 0) != (labels[:, 1] < 0))
            or np.any(labels[:, 0] > labels[:, 1])
        ):
            raise ValueError("Malformed full-reader distribution")
        z = logits.astype("f") / TEMP
        repeats = np.diff(ptr)
        mass = np.empty_like(z)
        # Work in moderate blocks so a whole fitting archive need not be expanded twice.
        for start in range(0, n, 2048):
            end = min(start + 2048, n)
            points = slice(ptr[start], ptr[end])
            v = z[points].astype("d")
            ix = ptr[start:end] - ptr[start]
            count = repeats[start:end]
            peak = np.maximum.reduceat(v, ix, axis=0)
            p = np.exp(v - np.repeat(peak, count, axis=0))
            mass[points] = p / np.repeat(np.add.reduceat(p, ix, axis=0), count, axis=0)
        return cls(ptr, mass, labels, valid)

    def partition(self, take, batch):
        """Emit null, visible token columns, then left and right for each endpoint."""
        n = len(take)
        base = self.ptr[take]
        count = self.ptr[take + 1] - base - 1
        if np.any(count > batch.n) or np.any(self.labels[take] >= batch.n[:, None]):
            raise ValueError("Targets outside the source")
        col = batch.column + batch.left[:, None]
        ok = batch.visible & (col < count[:, None])
        width = batch.ids.shape[1]
        y = np.zeros((n, width + 2, 2), dtype="f")
        y[:, 0] = self.mass[base]
        y[:, :width][ok] = self.mass[(base[:, None] + 1 + col)[ok]]
        # Sum the omitted sides directly, so tiny probabilities survive.
        x = np.arange(count.max())[None, :]
        p = self.mass[base[:, None] + 1 + np.minimum(x, count[:, None] - 1)]
        for side, keep in enumerate(
            [x < batch.left[:, None], x >= (batch.left + batch.size)[:, None]]
        ):
            y[:, width + side] = np.einsum("nt,ntc->nc", keep & (x < count[:, None]), p)
        label = self.labels[take]
        h = label - batch.left[:, None]
        hard = np.where(
            label < 0,
            0,
            np.where(
                h < 0,
                width,
                np.where(h >= batch.size[:, None], width + 1, batch.offset[:, None] + h),
            ),
        )
        return y, hard.astype("i"), self.valid[take].astype("f")
