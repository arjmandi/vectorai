"""A signed prefix code for every binary16 number in [-1,1], including both zeros."""

from dataclasses import dataclass

import numpy as np

from .grove import CELLS, DIM
from .guten import check
from .native import extension

START = 4
END = 11
BINS = 1 << (END - 1)
LIMIT = 0x3C00
COUNT = LIMIT + 1
VALUES = np.arange(COUNT, dtype="<u2").view("<f2").astype("d")
TAIL = {"raw": 5, "rank": 4, "spread": 5, "uniform": 0, "fitted": 0}
METHODS = tuple(TAIL)
BOUNDS = ("ball", "cap")
PRIMARY = ("fitted", "cap")


def check_raw(raw):
    check(raw.ndim == 3 and raw.shape[1:] == (CELLS, DIM) and len(raw) > 0)
    check(raw.dtype == np.dtype("<f2") and raw.flags.c_contiguous)
    v = raw.view("<u2").reshape(-1, DIM)
    check((v & 0x7FFF).max() <= LIMIT and (np.sum(raw.astype("d") ** 2, axis=-1) <= 1.01).all())
    return v


def histogram(raw):
    z = check_raw(raw)
    return np.bincount((z & 0x7FFF).ravel(), minlength=COUNT).astype("i8")


def allocation(counts):
    """Treat the mass of each discrete symbol as spread over its rounding interval."""
    x = VALUES
    check(
        counts.shape == (COUNT,)
        and counts.dtype.kind in "iu"
        and (counts >= 0).all()
        and counts.sum() > 0
    )
    mid = (x[1:] + x[:-1]) / 2
    dv = np.diff(np.r_[0.0, mid, 1.0])
    mass = np.cbrt((counts.astype("d") + 0.5) * dv**2)
    c = np.cumsum(mass)
    return (c - mass / 2) / c[-1]


def assign(counts, key):
    check(key in METHODS)
    c = allocation(counts)
    i = np.arange(COUNT)
    if key == "raw":
        return i >> 5
    if key == "rank":
        return i >> 4
    if key == "spread":
        # Strictly increasing full ranks. The last five bits can always hold the offset.
        return (i + np.floor((32767 - LIMIT) * c).astype(int)) >> 5
    if key == "uniform":
        return np.minimum(BINS - 1, np.floor(VALUES * BINS).astype(int))
    return np.floor(BINS * c).astype(int)


@dataclass(frozen=True)
class Dictionary:
    key: str
    labels: np.ndarray
    low: np.ndarray
    bits: np.ndarray
    means: np.ndarray

    @property
    def fixed(self):
        return TAIL[self.key]

    @property
    def size(self):
        # The forward lookup is only needed by the writer. Charge the shared
        # half-precision reconstruction levels, tail bases and widths in full.
        return self.low.nbytes + self.bits.nbytes + self.means.nbytes

    def audit(self):
        check(
            self.labels.dtype == self.low.dtype == self.means.dtype == np.dtype("<u2")
            and self.bits.dtype == np.uint8
        )
        check(self.labels.shape == (COUNT,) and self.means.shape == (4 * BINS,))
        check(self.bits.shape == self.low.shape == (BINS,) and self.bits.max() <= 14)
        check(self.labels.max() < BINS and (np.diff(self.labels.astype(int)) >= 0).all())
        check((self.low <= COUNT).all() and ((self.means & 0x7FFF) <= LIMIT).all())
        if self.fixed:
            check((self.bits == self.fixed).all())
        offset = np.arange(COUNT) - self.low[self.labels].astype("i4")
        check((offset >= 0).all() and (offset < (1 << self.bits[self.labels].astype(int))).all())
        return self

    def encode(self, raw):
        return extension("willow").Bank(
            check_raw(raw), self.labels, self.low, self.bits, self.means, self.fixed
        )

    def tail_bytes(self, raw):
        a = check_raw(raw)
        width = self.bits[self.labels[a & 0x7FFF]]
        return (width.sum(1, dtype="i8") + 7) // 8

    def reconstruction(self, raw, d):
        check(START <= d <= END and raw.dtype == np.float16)
        u = raw.view("u2")
        code = ((u >> 15) << 10) | self.labels[u & 0x7FFF]
        return self.means[(1 << d) + (code >> (END - d))].view("f2")


def train(counts, key):
    label = assign(counts, key)
    check(label.min() >= 0 and label.max() < BINS)
    edges = np.searchsorted(label, np.arange(BINS + 1)).astype(int)
    width = np.diff(edges)
    bits = np.maximum(0, np.ceil(np.log2(np.maximum(1, width)))).astype("u1")
    if TAIL[key]:
        check(bits.max() <= TAIL[key])
        bits.fill(TAIL[key])
    table = np.zeros(4 * BINS, "<f2")
    for d in range(START, END + 1):
        m = 1 << (d - 1)
        ix = label >> (END - d)
        n = np.bincount(ix, weights=counts, minlength=m)
        numerator = np.bincount(ix, weights=counts * VALUES, minlength=m)
        ends = np.searchsorted(ix, np.arange(m + 1))
        lo = VALUES[np.minimum(ends[:-1], LIMIT)]
        hi = VALUES[np.maximum(ends[1:] - 1, 0)]
        a = np.divide(numerator, n, out=(lo + hi) * 0.5, where=n > 0)
        table[2 * m : 3 * m] = a
        table[3 * m : 4 * m] = -a
    return Dictionary(
        key, label.astype("<u2"), edges[:-1].astype("<u2"), bits, table.view("<u2")
    ).audit()


def request(q, ix, n):
    check(q.shape == (len(ix), DIM) and ix.ndim == 2 and ix.size > 0 and ix.dtype.kind in "iu")
    check(ix.max() < n and ix.min() >= 0 and np.isfinite(q).all())
    check((np.sum(q.astype("d") ** 2, axis=1) <= 1.01).all())
    return np.ascontiguousarray(q, dtype="d"), np.ascontiguousarray(ix, dtype="i4")


def ledger(depths, tails, cap, fixed):
    check(depths.ndim == 3 and depths.shape[-1] == CELLS and depths.dtype == np.uint8)
    check(tails.shape == depths.shape and tails.dtype.kind in "iu")
    check((depths >= START).all() and (depths <= END + 1).all())
    active = depths == END + 1
    d = np.minimum(depths.astype("i8"), END)
    pieces = dict(
        head=int((d * (DIM // 8)).sum()),
        bounds=int(2 * (d - START + 1).sum()),
        norm=4 * d.size if cap else 0,
        offsets=0 if fixed else int(active.sum()) * 4,
        suffix=int(tails[active].sum()),
    )
    return dict(**pieces, bytes=sum(pieces.values()))
