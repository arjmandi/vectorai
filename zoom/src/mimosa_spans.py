"""Exact interval objectives on a ragged, contiguous book record."""

import numpy as np

from .native import extension

MODES = ("endpoints", "conditioned", "average", "halves", "additive", "scaled", "transport")
EMPTY = np.empty((0, 3), dtype=np.int32)
EMPTY.flags.writeable = False


def addresses(a):
    x = np.asarray(a)
    if x.dtype.kind not in "iu" or (x.size and (x.min() < 0 or x.max() >= 2**31)):
        raise ValueError("Nonintegral or out-of-range word address")
    return np.ascontiguousarray(x, dtype=np.int32)


def joint(x, ptr, bias, lengths, group, mode, marks=None, limit=0):
    """Return totals, passage mass, ranked intervals, and derivatives of summed loss.

    Passing no marks means inference. An empty table of marks explicitly trains
    all questions against the one empty event. Intervals never cross passages.
    """
    return extension("mimosa").evaluate(
        x,
        addresses(ptr),
        bias,
        lengths,
        EMPTY if marks is None else addresses(marks),
        group,
        MODES.index(mode),
        limit,
        marks is not None,
    )


def independent(x, ptr, bias, group, marks):
    """Two independent endpoint objectives, each with a separate empty event.

    Return per-question loss sums plus the derivatives w.r.t. x and bias.
    A span contributes the same mass to both of its endpoints.
    """
    x, bias = np.asarray(x, dtype=float), np.asarray(bias, dtype=float)
    ptr, marks = addresses(ptr), addresses(marks)
    m = len(bias)
    if (
        ptr.shape != (m + 1,)
        or group <= 0
        or m % group
        or ptr[0] != 0
        or np.any(np.diff(ptr) <= 0)
        or x.shape != (ptr[-1], 4)
        or bias.shape != (m,)
        or marks.ndim != 2
        or marks.shape[1] != 3
        or not np.isfinite(x).all()
        or not np.isfinite(bias).all()
    ):
        raise ValueError("Invalid endpoint data")
    j, a, b = marks.T
    if np.any(j >= m) or np.any((ptr[j] > a) | (a >= b) | (ptr[j + 1] < b)):
        raise ValueError("Endpoint outside its passage")
    h = j // group
    count = np.bincount(h, minlength=m // group)
    d = 1.0 / count[h]
    y = x[:, :2] + np.repeat(bias * 0.5, np.diff(ptr))[:, None]
    loss = np.zeros(m // group)
    grad = np.zeros_like(x)
    for i, (left, r) in enumerate(zip(ptr[:-1:group], ptr[group::group], strict=True)):
        s = y[left:r]
        top = np.maximum(0, s.max(0))
        w = np.exp(s - top)
        z = np.exp(-top) + w.sum(0)
        grad[left:r, :2] = w / z
        loss[i] = (top + np.log(z)).sum()
    np.add.at(loss, h, -d * (y[a, 0] + y[b - 1, 1]))
    np.add.at(grad[:, 0], a, -d)
    np.add.at(grad[:, 1], b - 1, -d)
    db = 0.5 * np.add.reduceat(grad[:, :2].sum(1), ptr[:-1])
    return loss, grad, db
