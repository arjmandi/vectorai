"""Capture of a path at any visible quotation. A completion, not a reconstruction."""

from dataclasses import dataclass

import numpy as np

from .native import extension
from .route import grid
from .window_flow import ids


def engine():
    return extension("quotation_index")


def floats(x):
    return np.ascontiguousarray(x, dtype=float)


@dataclass
class Process:
    start: np.ndarray
    next: np.ndarray
    end: np.ndarray

    @classmethod
    def from_grid(cls, value, tol=2.0e-6):
        """Recover the unique path counts from the upper triangular table."""
        v = grid(value)
        if v.ndim != 2:
            raise ValueError("Check interval score")
        x = np.triu(v)
        h = x.diagonal()
        above = np.roll(x, -1, 0)
        d = np.triu(np.roll(x, 1, 1) + above - x - np.roll(above, 1, 1), 1)
        if (
            d.min() < -tol
            or h.min() < -tol
            or np.any(d.sum(0) > h + tol)
            or np.any(d.sum(1) > h + tol)
        ):
            raise ValueError("Incompatible field")
        h = h.clip(min=0.0)
        d = d.clip(min=0.0)
        for axis in (0, 1):
            total = d.sum(axis)
            ratio = np.divide(h, total, out=np.ones_like(h), where=total > h)
            d *= ratio if axis == 0 else ratio[:, None]
        start = (h - d.sum(0)).clip(min=0.0)
        p = np.divide(d, h[:, None], out=np.zeros_like(d), where=h[:, None] > 0)
        end = (1 - p.sum(1)).clip(min=0.0)
        return cls(start, p, end)

    def visit(self, x):
        """Expected captures and their derivatives with respect to block exposures."""
        z = np.asarray(x, float)
        if z.shape != self.start.shape or not np.isfinite(z).all() or np.any((z < 0) | (z > 1)):
            raise ValueError("Expected exposure probabilities")
        arriving = self.start.copy()
        missed = self.end.copy()
        for i in range(len(z)):
            arriving[i + 1 :] += arriving[i] * (1 - z[i]) * self.next[i, i + 1 :]
        for j in range(len(z) - 1, 0, -1):
            missed[:j] += missed[j] * (1 - z[j]) * self.next[:j, j]
        return arriving @ z, arriving * missed

    def capture(self, share):
        """One score for each quotation subset. Share[i,q] is the share of block i in run q."""
        return engine().capture(*(floats(v) for v in (self.start, self.next, self.end, share)))


@dataclass
class Layout:
    sizes: np.ndarray
    term: np.ndarray
    share: np.ndarray
    left: np.ndarray
    right: np.ndarray
    owners: np.ndarray

    @classmethod
    def build(cls, view, counts, width=8):
        x = np.asarray(view, int)
        counts = np.asarray(counts)
        if (
            x.ndim != 1
            or not len(x)
            or np.any(np.diff(x) < 1)
            or counts.shape != x.shape
            or counts.dtype.kind not in "iu"
            or np.any(counts < 0)
            or width < 1
        ):
            raise ValueError("Check offered addresses or scoring-token counts")
        boundaries = np.r_[0, np.flatnonzero(np.diff(x) > 1) + 1, len(x)]
        sizes = np.diff(boundaries)
        r = len(sizes)
        if r > 16:
            raise ValueError("Exact subset analysis stops at 16 runs")
        owners = np.repeat(np.arange(r), sizes)
        block = np.arange(len(x)) // width
        n = block[-1] + 1
        table = np.zeros((n, r), float)
        np.add.at(table, (block, owners), counts)
        term = table.sum(0).astype(int)
        # Blocks without any scoring token have zero learned mass. Keep a
        # normalized distribution even here, using whitespace word shares.
        empty = table.sum(1) == 0
        if empty.any():
            np.add.at(table, (block, owners), empty[block].astype(int))
        share = table / table.sum(1, keepdims=True)
        return cls(
            sizes, term, share, boundaries[:-1] // width, (boundaries[1:] - 1) // width, owners
        )

    def interpolate(self, tables):
        score = grid(tables)
        if score.shape[-1] != len(self.share):
            raise ValueError("Field and quotation sizes differ")
        n = len(self.sizes)
        i, j = np.triu_indices(n)
        lo, r = self.left[i], self.right[j]
        prev = np.pad(self.share.cumsum(1), ((0, 0), (1, 0)))
        a = 1 - prev[lo, i]
        b = prev[r, j + 1]
        left = score[..., lo, r]

        def part(u, v):
            valid = u <= v
            return score[..., np.minimum(u, len(self.share) - 1), np.maximum(v, 0)] * valid

        paired = (
            left * a * b
            + part(lo + 1, r) * (1 - a) * b
            + part(lo, r - 1) * a * (1 - b)
            + part(lo + 1, r - 1) * (1 - a) * (1 - b)
        )
        single = left * np.clip(prev[lo, j + 1] - prev[lo, i], 0, 1)
        result = np.zeros((*score.shape[:-2], n, n))
        result[..., i, j] = np.where(lo == r, single, paired)
        return result

    def exact(self, x, y):
        return engine().exact(ids(x), ids(y), ids(self.term))


def intervals(r):
    if r < 1 or r > 16:
        raise ValueError("Check number of runs")
    p = np.left_shift(1, np.arange(r + 1))
    return np.triu(p[None, 1:] - p[:-1, None]).astype(np.int32)


def totals(x):
    """Expand additive amounts to exact subset sums."""
    v = np.asarray(x)
    if v.ndim < 1 or not 1 <= v.shape[-1] <= 16:
        raise ValueError("Expected one to sixteen amounts")
    out = np.zeros((*v.shape[:-1], 1 << v.shape[-1]), dtype=v.dtype)
    for j in range(v.shape[-1]):
        k = 1 << j
        out[..., k : k * 2] = out[..., :k] + v[..., j : j + 1]
    return out


def combine(mask, mass, n):
    return engine().coverage(ids(mask), floats(mass), n)
