"""Support functions, subgradient statistics and sparse evaluation."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from .native import extension
from .vertex_data import D, N

EMPTY = np.empty(0, np.float32)


def directions(q):
    if (
        q.ndim != 3
        or q.dtype != np.float32
        or q.shape[1:] != (N, D)
        or not len(q)
        or not np.isfinite(q).all()
        or np.max(np.abs(q)) > 2
    ):
        raise ValueError("Check query layout or range")
    return np.ascontiguousarray(q.reshape(-1, D))


def checked(matrix):
    if matrix.ndim != 2 or matrix.shape[1] != D or matrix.dtype not in (np.float16, np.float32):
        raise ValueError("Check vector layout")
    a = np.ascontiguousarray(matrix, dtype=np.float32)
    if not np.isfinite(a).all() or np.max(np.abs(a)) > 8:
        raise ValueError("Out of range")
    return a


def checked_ptr(ptr, n, minimum=1):
    if (
        ptr.ndim != 1
        or not 1 <= len(ptr) - 1 <= 65535
        or ptr.dtype.kind not in "iu"
        or ptr[0] != 0
        or ptr[-1] != n
        or ptr.max() > n
        or ptr.min() < 0
        or np.min(np.diff(ptr.astype(np.int64))) < minimum
    ):
        raise ValueError("Check passage boundaries")
    return ptr.astype(np.int64)


@dataclass
class Support:
    value: np.ndarray
    slope: np.ndarray | None
    opened: int
    probes: int


def direct(q, vectors, ptr, gradient=True, batch=6, group_block=672):
    """Mean of 32 support values and mean exposed vector, with bounded scratch."""
    z = directions(q)
    p = checked_ptr(ptr, len(vectors))
    if not 1 <= batch <= 2048 or group_block < 1:
        raise ValueError("Bad block size")
    groups = len(p) - 1
    y = np.empty((len(q), groups), float)
    slope = np.empty((groups, D), float) if gradient else None
    mod = extension("vertices")
    for start in range(0, groups, group_block):
        end = min(start + group_block, groups)
        u = p[start : end + 1]
        a = checked(vectors[u[0] : u[-1]])
        local = (u - u[0]).astype("i")
        if gradient:
            frequency = np.zeros(len(a), np.int64)
        for i in range(0, len(q), batch):
            block = z[i * N : (i + batch) * N] @ a.T
            score, counts = mod.dense(block, local, gradient)
            y[i : i + len(score), start:end] = score
            if gradient:
                frequency += counts
        if gradient:
            hits = np.add.reduceat(frequency, local[:-1])
            if not np.all(hits == len(z)):
                raise ArithmeticError("Lost a maximizing vertex")
            slope[start:end] = np.add.reduceat(a * frequency[:, None], local[:-1], axis=0) / len(z)
    return Support(y / N, slope, len(z) * len(vectors), len(z) * len(vectors))


def grouped_sum(label, a, n):
    """Sum rows in each group in source order without a one-hot dense matrix."""
    if len(label) != len(a) or label.ndim != 1 or a.ndim != 2:
        raise ValueError("Invalid grouped sum")
    x = csr_matrix(
        (np.ones(len(label), dtype=a.dtype), (label, np.arange(len(label)))),
        shape=(n, len(label)),
    )
    return x @ a


@dataclass
class Words:
    anchor: np.ndarray
    marker: np.ndarray
    codes: np.ndarray
    vectors: np.ndarray
    rate: np.ndarray
    groups: np.ndarray
    slots: np.ndarray
    # Mean residual for each (paragraph, word type) pair, used only at write time.
    individual: np.ndarray


def combine(vectors, p, ids):
    p = checked_ptr(p, len(vectors), minimum=3)
    v = checked(vectors)
    if (
        ids.shape != (len(v),)
        or ids.dtype.kind not in "iu"
        or ids.max() >= 30522
        or ids.min() < 0
        or np.any(ids[p[:-1]] != 101)
        or np.any(ids[p[:-1] + 1] != 2)
        or np.any(ids[p[1:] - 1] != 102)
    ):
        raise ValueError("Wrong masked positions")
    start = p[:-1]
    anchor = 0.5 * (v[start] + v[p[1:] - 1])
    marker = v[start + 1] - anchor
    use = np.ones(len(ids), bool)
    use[start] = use[start + 1] = use[p[1:] - 1] = False
    if not use.any():
        raise ValueError("No lexical occurrences")
    typ, inverse, cnt = np.unique(ids[use], return_inverse=True, return_counts=True)
    order = np.argsort(-cnt, kind="stable")
    last = np.argsort(order)[inverse]
    g = np.repeat(np.arange(len(start)), np.diff(p) - 3)
    x = v[use] - anchor[g]
    means = grouped_sum(last, x.astype(float), len(order)) / cnt[order, None]
    keys, dest, frequency = np.unique(g * 65536 + last, return_inverse=True, return_counts=True)
    per_edge = grouped_sum(dest, x, len(keys)) / frequency.astype("f")[:, None]
    return Words(
        anchor,
        marker,
        typ[order],
        means.astype("f"),
        cnt[order],
        (keys // 65536).astype("i"),
        (keys % 65536).astype("i"),
        per_edge,
    )


class Index:
    """Apply one compact local support function, expressed relative to zero."""

    def __init__(self, total, records, groups, slots, axis=None, bumps=None, marker=None):
        self.table = checked(records)
        if (
            groups.ndim != 1
            or groups.dtype.kind not in "iu"
            or slots.shape != groups.shape
            or slots.dtype.kind not in "iu"
            or not len(slots)
            or slots.min() < 0
            or slots.max() >= len(records)
            or groups.min() < 0
            or groups.max() >= total
        ):
            raise ValueError("Invalid incidence")
        j = np.argsort(slots, kind="stable")
        self.g = groups[j].astype("i")
        self.v = slots[j].astype("i")
        self.groups = total
        counts = np.bincount(self.v, minlength=len(records))
        ptr = np.r_[0, np.cumsum(counts)].astype("i")
        self.axis = None
        self.bumps = EMPTY
        if bumps is not None:
            if (
                axis is None
                or axis.shape != (D,)
                or bumps.shape != slots.shape
                or not np.isfinite(axis).all()
                or not np.isfinite(bumps).all()
                or np.max(np.abs(bumps)) > 8
                or np.max(np.abs(axis)) > 1
            ):
                raise ValueError("Invalid displacements")
            self.axis = np.ascontiguousarray(axis, dtype="f")
            self.bumps = np.ascontiguousarray(bumps[j], dtype="f")
        self.extra = checked(marker) if marker is not None else None
        if self.extra is not None and len(self.extra) != total:
            raise ValueError("Invalid marker count")
        self.reader = extension("vertices").Reader(total, ptr, self.g, self.bumps)

    def products(self, z):
        x = z @ self.table.T
        e = z @ self.axis if self.axis is not None else EMPTY
        m = z @ self.extra.T if self.extra is not None else EMPTY
        return x, e, m

    def apply(self, q, gradient=True, batch=8, floor=0):
        """One pass with optional active-face statistics for the writer."""
        z = directions(q)
        if not 1 <= batch <= 2048:
            raise ValueError("Bad direction batch")
        y = np.empty((len(q), self.groups), float)
        count = np.zeros(len(self.v), np.int64) if gradient else None
        extra = np.zeros(self.groups, np.int64) if gradient and self.extra is not None else None
        opened = probes = 0
        for i in range(0, len(q), batch):
            block = z[i * N : (i + batch) * N]
            val, f, u, a, b = self.reader.read(*self.products(block), gradient, floor)
            y[i : i + len(val)] = val
            if gradient:
                count += f
                if extra is not None:
                    extra += u
            opened += a
            probes += b
        slope = None
        if gradient:
            # Accumulate only active incidences.
            which = np.flatnonzero(count)
            x = self.table[self.v[which]].astype(float)
            if self.axis is not None:
                x += self.bumps[which, None].astype(float) * self.axis
            slope = grouped_sum(self.g[which], count[which, None] * x, self.groups)
            if extra is not None:
                slope += self.extra * extra[:, None]
            slope /= len(z)
        return Support(y / N, slope, opened, probes)
