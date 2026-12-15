"""Optimal nested contiguous excerpts with arbitrary rewards for the windows at each level."""

from dataclasses import dataclass
from operator import index

import numpy as np

from .native import extension


@dataclass(frozen=True)
class Chain:
    intervals: tuple
    values: tuple

    def mean(self):
        return float(np.mean(self.values))

    def nested(self):
        return all(
            a == b or (c <= a and b <= d)
            for (a, b), (c, d) in zip(self.intervals, self.intervals[1:], strict=False)
        )


def rewards(units, target, cap, breaks=None):
    """Use a sequence of tokens for each display unit. One whitespace word can yield 0..n."""
    cap = index(cap)
    n = len(units)
    if cap < 0:
        raise ValueError("Check cap")
    mapping = {}

    def encode(v):
        return [mapping.setdefault(a, len(mapping)) for a in v]

    row = [encode(group) for group in units]
    data = extension("window_lcs").scores(row, encode(target), min(n, cap))
    boundaries = np.ones(n + 1, bool)
    if breaks is not None:
        boundaries[:] = False
        if any(not 0 <= b <= n for b in breaks):
            raise ValueError("Check sentence boundaries")
        boundaries[list(breaks)] = True
    for length in range(1, len(data)):
        k = n + 1 - length
        data[length, k:] = -np.inf
        if breaks is not None:
            data[length, :k][~(boundaries[:k] & boundaries[length:])] = -np.inf
    return data


def close(values, max_width):
    """Max and witness over every contained interval. Tie preference is short, then early."""
    n = values.shape[1] - 1
    if not len(values) - 1 <= max_width <= n:
        raise ValueError("Invalid width")
    best = np.full((max_width + 1, n + 1), -np.inf)
    best[: len(values)] = values
    which = np.arange(best.size, dtype=np.int64).reshape(best.shape)
    for width in range(1, max_width + 1):
        m = n + 1 - width
        a = best[width, :m]
        k = which[width, :m]
        for offset in (0, 1):
            b = best[width - 1, offset : offset + m]
            ids = which[width - 1, offset : offset + m]
            take = (b > a) | ((b == a) & (ids < k))
            np.copyto(a, b, where=take)
            np.copyto(k, ids, where=take)
    return best, which


def parse(tables):
    scores = [np.array(t, dtype="d", copy=True) for t in tables]
    if not scores:
        raise ValueError("At least one scale is required")
    if any(t.ndim != 2 for t in scores):
        raise ValueError("Expected length and start arrays")
    n = scores[0].shape[1] - 1
    for row in scores:
        if (
            row.shape[1] != n + 1
            or not 1 <= len(row) <= n + 1
            or np.isnan(row).any()
            or np.isposinf(row).any()
            or not (row[0] == 0).all()
        ):
            raise ValueError("Require one zero-valued empty option at each position")
        for size in range(1, len(row)):
            row[size, n + 1 - size :] = -np.inf
    return scores


def finish(tables, indices):
    intervals = []
    values = []
    for matrix, idx in zip(tables, indices, strict=True):
        length, start = divmod(int(idx), matrix.shape[1])
        values.append(float(matrix[length, start]))
        intervals.append((start, start + length) if length else (0, 0))
    return Chain(tuple(intervals), tuple(values))


def solve(tables):
    scores = parse(tables)
    width = max(len(a) - 1 for a in scores)
    prev = 0
    history = []
    for i, vals in enumerate(scores):
        joint = vals + (prev[: len(vals)] if i else 0)
        if i + 1 < len(scores):
            prev, ptr = close(joint, width)
            history.append(ptr)
    ids = [int(joint.argmax())]
    for ptr in reversed(history):
        ids.append(ptr.flat[ids[-1]])
    result = finish(scores, ids[::-1])
    assert result.nested()
    return result


def direct(tables, kind):
    scores = parse(tables)
    if kind == "independent":
        return finish(scores, [t.argmax() for t in scores])
    if kind not in ("forward", "backward"):
        raise ValueError(kind)
    backward = kind == "backward"
    ids = []
    prev = None
    for t in reversed(scores) if backward else scores:
        filtered = t
        if prev is not None:
            size, start = divmod(int(prev), t.shape[1])
            length, left = np.ogrid[: len(t), : t.shape[1]]
            if backward:
                allow = (length == 0) | ((left >= start) & (left + length <= start + size))
            else:
                allow = (size == 0) | ((left <= start) & (left + length >= start + size))
            filtered = np.where(allow, t, -np.inf)
        prev = int(filtered.argmax())
        if not np.isfinite(filtered.flat[prev]):
            raise ValueError("The chosen first window cannot extend")
        ids.append(prev)
    return finish(scores, ids[::-1] if backward else ids)
