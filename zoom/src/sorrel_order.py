"""Ordered within-crop probabilities. Does not read annotations or proposal text."""

import numpy as np

from .guten import check

METHODS = ("original", "lower", "raise", "pairs", "diffusion", "tree", "direct", "field")
TARGET = METHODS.index("tree")


def pool(x, y):
    # For equal weights, pooling two inverted forecasts puts both at their mean.
    return np.where(x > y, (x + y) / 2, x), np.where(x > y, (x + y) / 2, y)


def roots(c, u, v, parent):
    """Solve all scalar crop problems in one sorted frame."""
    m = len(c)
    if not len(parent):
        return c.copy()
    counts = np.bincount(parent, minlength=m)
    order = np.argsort(parent, kind="stable")
    col = np.empty(len(parent), "i")
    col[order] = np.arange(len(parent)) - np.repeat(np.cumsum(counts) - counts, counts)
    values = np.zeros((m, 2 * int(counts.max())))
    values[parent, 2 * col] = u
    values[parent, 2 * col + 1] = v
    top = np.sort(values)[:, ::-1]
    q = (c[:, None] + np.cumsum(top, axis=1)) / np.arange(2, 2 + top.shape[1])
    return np.maximum(c, q.max(axis=1))


def bracketing(c, u, v, parent):
    """Independent root solver, no sorting, no assumption on parent order."""
    a, b = c.copy(), np.ones_like(c)
    for _ in range(44):
        t = (a + b) / 2
        q = t[parent]
        excess = np.maximum(u - q, 0) + np.maximum(v - q, 0)
        high = t - c >= np.bincount(parent, weights=excess, minlength=len(c))
        a = np.where(high, a, t)
        b = np.where(high, t, b)
    return (a + b) / 2


def compute(c, x, y, parent):
    check(len(parent) == len(x) == len(y) and (parent >= 0).all() and (parent < len(c)).all())
    check(all(np.isfinite(a).all() and (a >= 0).all() and (a <= 1).all() for a in (c, x, y)))
    u, v = pool(x, y)
    z = roots(c, u, v, parent)
    check(np.all(np.abs(z - bracketing(c, u, v, parent)) <= 2.0e-13))
    clipped = z[parent]
    tree = (z, np.minimum(u, clipped), np.minimum(v, clipped))
    lower = np.minimum(y, c[parent])
    upper = np.maximum(x, y)
    big = c.copy()
    np.maximum.at(big, parent, upper)
    degree = np.bincount(parent, minlength=len(c))
    eta = 1 / max(int(degree.max(initial=0)), 2 if len(parent) else 1)
    dx = np.maximum(0, x - y) * eta
    dy = np.maximum(0, y - c[parent]) * eta
    step = c + np.bincount(parent, weights=dy, minlength=len(c)), x - dx, y + dx - dy
    return ((c, x, y), (c, np.minimum(x, lower), lower), (big, x, upper), (c, u, v), step, tree)


def estimates(e):
    def raw(c, q):
        return c[:, 1], q[:, 0], q[:, 1]

    sources = (raw(e.pc[:, i].astype("d"), e.ps[:, i].astype("d")) for i in range(2))
    direct, field = sources
    avg = raw(e.pc.mean(1, dtype="d"), e.ps.mean(1, dtype="d"))
    all_rows = (*compute(*avg, e.father), direct, field)
    values = tuple(np.stack(seq) for seq in zip(*all_rows, strict=True))
    for k in (1, 2, TARGET):
        c, x, y = (u[k] for u in values)
        check((x <= y).all() and (y <= c[e.father]).all())
    check(
        all(
            np.isfinite(v).all()
            and v.min(initial=0) >= -1.0e-14
            and v.max(initial=0) <= 1 + 1.0e-14
            for v in values
        )
    )
    return values
