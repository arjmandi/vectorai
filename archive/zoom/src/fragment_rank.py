"""Sampling and address alignment for direct fragment readers."""

import numpy as np


def marks(meta, ids):
    """For training. Return zero rows even when no needed address survived."""
    hit = []
    row = []
    count = []
    if len(meta["target"]) != len(ids) or ids.ndim != 2:
        raise ValueError("Check number of questions")
    for i, labels in enumerate(meta["target"]):
        options = [meta["aligned"][k] for k in labels]
        if not len(options) or any(len(a) != 1 for a in options):
            continue
        required = {a[0] for a in options}
        if len(required) != len(labels) or not 1 <= len(required) <= 4:
            raise ValueError("Need one distinct address per label")
        if len(np.unique(ids[i])) != ids.shape[1]:
            raise ValueError("A proposal must be distinct")
        row.append(i)
        hit.append(np.isin(ids[i], list(required)))
        count.append(len(required))
    return (
        np.array(row, dtype="i"),
        np.array(hit, bool).reshape(-1, ids.shape[1]),
        np.array(count, "i"),
    )


def sample(hit, seed, head=48, tail=64):
    """All positives, every early address and uniform draws without replacement in the tail."""
    if hit.ndim != 2 or hit.dtype != bool or head < 0 or tail <= 0 or head + tail > hit.shape[1]:
        raise ValueError("Invalid sample")
    n, p = hit.shape
    keep = hit.copy()
    keep[:, :head] = True
    rng = np.random.default_rng(seed)
    forced = keep.copy()
    for x in keep:
        x[head + rng.choice(p - head, tail, replace=False)] = True
    rows, cols = np.nonzero(keep)
    weights = np.where(forced[rows, cols], 1.0, (p - head) / tail)
    return rows, cols, weights


def supplement(value, ids, features):
    """Pad local reviewer features outside the paid prefix. Use an explicit observation flag."""
    x = np.asarray(features)
    if (
        value.ndim != 2
        or ids.ndim != 2
        or x.ndim != 3
        or x.shape[:2] != value.shape
        or value.shape[0] != len(ids)
        or value.shape[1] > ids.shape[1]
    ):
        raise ValueError("Incompatible prefix")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite review")
    out = np.zeros((*ids.shape, x.shape[-1] + 1), dtype="f")
    size = value.shape[1]
    out[:, :size, 0] = 1
    out[:, :size, 1:] = x
    return out
