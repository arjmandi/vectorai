"""Scoring only the positions requested by a live policy."""

from dataclasses import dataclass

import numpy as np

from .last import CUTS, RULES, Walk, next_group, one_jump, proportional
from .native import extension
from .vertex_data import D, N
from .vertex_packet import Expanded
from .vertex_support import EMPTY, Index, checked, checked_ptr


def query(x):
    if (
        x.shape != (N, D)
        or x.dtype != np.float32
        or not np.isfinite(x).all()
        or np.max(np.abs(x)) > 2
    ):
        raise ValueError("Check question")
    return np.ascontiguousarray(x)


def best(y, k):
    if y.dtype == np.float32:
        return extension("last").best32(y, k)
    if y.dtype == np.float64:
        return extension("last").best(y, k)
    raise ValueError("Invalid score dtype")


class Affine:
    def __init__(self, record):
        self.groups = record.groups
        self.slope = np.ascontiguousarray(record.slopes, dtype=np.float64)
        self.bias = record.bias.astype(float)
        self.mean = record.mean.astype(float)
        self.size = self.slope.nbytes + self.bias.nbytes + self.mean.nbytes

    def affine(self, q):
        return self.slope @ (q.mean(axis=0, dtype=np.float64) - self.mean) + self.bias


class Coarse(Affine):
    def __init__(self, record):
        super().__init__(record)
        r = record.index
        if not isinstance(r, Index):
            raise ValueError("Expect a word memory")
        self.table = r.table
        self.extra = r.extra
        self.axis = r.axis
        self.reader = r.reader
        self.size += self.table.nbytes + 4 * (len(r.g) + len(r.table) + 1)
        if self.axis is not None:
            self.size += self.axis.nbytes + 4 * len(r.g) + 8 * len(r.table)
        if self.extra is not None:
            self.size += self.extra.nbytes

    def full(self, q):
        dot = q @ self.table.T
        plane = EMPTY if self.axis is None else q @ self.axis
        marker = EMPTY if self.extra is None else q @ self.extra.T
        y = self.reader.read(dot, plane, marker, False, 0)[0][0]
        return y / N + self.affine(q)


@dataclass
class Prepared:
    reader: object
    center: np.ndarray
    slope: np.ndarray
    marker: np.ndarray
    bias: np.ndarray
    table: np.ndarray

    def read(self, ids):
        return self.reader.read(ids, self.center, self.slope, self.marker, self.bias, self.table)


class Fine(Affine):
    def __init__(self, record, bits=4):
        super().__init__(record)
        r = record.index
        if not isinstance(r, Expanded) or not 3 <= r.residual.width <= 14 or bits not in (4, 8):
            raise ValueError("Expect single-plane context")
        self.bits = bits
        self.centers = r.centers
        self.all = np.arange(self.groups, dtype="i")
        self.marker = r.marker
        self.axis = r.atlas.axis
        pack = r.residual
        m = 8 * (pack.width - 2)
        self.projection = np.ascontiguousarray(r.atlas.context[:, :m].T * r.atlas.tangent[:m, None])
        self.reader = extension("last").Signs(
            r.ends.astype("i"),
            r.slots.astype("i"),
            len(r.centers),
            pack.packed,
            pack.amplitude.astype("f") * np.float32(pack.scale),
            pack.offsets(slice(None)),
        )
        self.size += (
            self.centers.nbytes
            + self.reader.size()
            + self.projection.nbytes
            + self.all.nbytes
            + self.axis.nbytes
            + (0 if self.marker is None else self.marker.nbytes)
        )

    def prepare(self, q):
        return Prepared(
            self.reader,
            self.centers @ q.T,
            q @ self.axis,
            self.marker @ q.T if self.marker is not None else EMPTY,
            self.affine(q),
            self.reader.lookup(self.projection @ q.T, self.bits),
        )

    def full(self, q):
        return self.prepare(q).read(self.all)


class Full:
    def __init__(self, doc, ptr):
        self.doc = checked(doc)
        self.ptr = checked_ptr(ptr, len(doc)).astype("i")
        if np.max(np.diff(self.ptr)) > 300:
            raise ValueError("Too many positions")
        self.groups = len(ptr) - 1
        self.size = self.doc.nbytes + self.ptr.nbytes
        self.mod = extension("vertices")
        self.ops = extension("last")

    def full(self, q, step):
        if not isinstance(step, int) or step <= 0:
            raise ValueError("Specify a block size")
        p = self.ptr
        y = np.empty(self.groups, float)
        for i in range(0, self.groups, step):
            j = min(i + step, self.groups)
            z = q @ self.doc[p[i] : p[j]].T
            y[i:j] = self.mod.dense(z, p[i : j + 1] - p[i], False)[0][0]
        return y / N

    def prepare(self, q):
        return Gather(self, q)


@dataclass
class Gather:
    owner: Full
    q: np.ndarray

    def read(self, ids):
        a = self.owner
        x, p = a.ops.gather(a.doc, a.ptr, ids)
        return a.mod.dense(self.q @ x.T, p, False)[0][0] / N


def median3(a, b, c):
    return float(max(min(a, b), min(max(a, b), c)))


def execute(cheap, prepared, k, rule, t):
    """Call the fine reader on the actual prefix. No backfill using full scores."""
    n = len(cheap)
    if k not in CUTS or n < k or rule not in RULES or np.isnan(t) or cheap.ndim != 1:
        raise ValueError("Bad request")
    if rule == "factor":
        m = proportional(n, k, t)
        ids = best(cheap, m)
        y = prepared.read(ids)
        calls = 1
    else:
        ids = best(cheap, n)
        b = cheap[ids].astype(float)
        scale = max(float(b.std()), 1e-12)
        calls = 1
        if rule == "margin":
            m = one_jump(b, k, b[k - 1], t, 0, scale)
            y = prepared.read(ids[:m])
        else:
            m = k
            y = prepared.read(ids[:k])
            shift = 0.0 if rule == "no_shift" else median3(*(y[:3] - b[:3]))
            if rule == "once":
                m = one_jump(b, k, y.min(), t, shift, scale)
                if m > k:
                    y = np.r_[y, prepared.read(ids[k:m])]
                    calls += 1
            else:
                pieces = [y]
                top = np.sort(y)[::-1]
                while m < n:
                    count = next_group(b, top, m, k, t, shift, scale)
                    if count == 0:
                        break
                    v = prepared.read(ids[m : m + count])
                    pieces.append(v)
                    top = np.sort(np.concatenate((top, v)))[::-1][:k]
                    m += count
                    calls += 1
                if calls > 1:
                    y = np.concatenate(pieces)
    if y.shape != (m,) or not np.isfinite(y).all():
        raise ValueError("Incomplete scores")
    order = np.lexsort((ids[:m], -y))[:k]
    return Walk(m, calls, tuple(ids[order]))
