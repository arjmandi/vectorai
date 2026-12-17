"""Strong direct control. Optimize the exact forecast over every shared center in a book."""

import numpy as np

from .guten import WIDTHS, center, check, nested
from .guten_windows import exact


def values(spans, weight, starts, widths=WIDTHS):
    begin = starts[..., None]
    end = begin + np.asarray(widths)[..., None]
    inside = (begin <= spans[:, 0]) & (spans[:, 1] <= end)
    return inside @ weight


def common(spans, weight, n, widths=WIDTHS):
    data = exact(spans, "i8")
    w = exact(widths, "i8")
    m = exact(weight, "i8")
    check(data.shape == (len(m), 2) and m.ndim == 1 and w.ndim == 1 and len(w) > 0)
    check(0 < n <= 100000000 and (w > 0).all() and (np.diff(w) > 0).all() and w[-1] <= n)
    check((data[:, 0] >= 0).all() and (data[:, 1] <= n).all() and (data[:, 1] > data[:, 0]).all())
    check((m >= 0).all() and float(m.astype("d").sum()) * len(w) <= 2**60)
    # Position c means start c - floor((w-1)/2) before clamping to physical edges.
    a, b = data.T
    i, j = np.nonzero(b - a <= w[:, None])
    v = w[i]
    d = (v - 1) // 2
    left = np.where(b[j] <= v, 0, b[j] - v + d)
    stop = np.where(a[j] >= n - v, n, a[j] + 1 + d)
    check(((0 <= left) & (left < stop) & (stop <= n)).all())
    x = np.concatenate(([0], left, stop))
    change = np.concatenate(([0], m[j], -m[j]))
    order = np.argsort(x, kind="stable")
    x = x[order]
    at = np.r_[0, 1 + np.flatnonzero(np.diff(x))]
    gain = np.cumsum(np.add.reduceat(change[order], at))
    t = np.argmax(gain)
    pos = int(x[at[t]])
    starts = center(pos, n, w)
    credit = values(data, m, starts, w)
    check(credit.sum() == gain[t] and pos < n and nested(starts, n, w))
    return starts, credit, pos
