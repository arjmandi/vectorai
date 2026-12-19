"""Common evidence controls and a threshold chosen only on development predictions."""

import numpy as np

from .show_evidence import CAPS, add_best, optimize, ordered_view


def choose_threshold(y, score):
    y = y.ravel()
    x = score.ravel()
    if not (x.shape == y.shape and np.isfinite(x).all() and y.any() and y.dtype == bool):
        raise ValueError("Invalid training data")
    order = np.argsort(-x, kind="stable")
    q = x[order]
    stops = np.flatnonzero(np.r_[q[:-1] != q[1:], True])
    hits = y[order].cumsum()[stops]
    f = 2 * hits / (y.sum() + stops + 1)
    i = np.argmax(f)
    return float(q[stops[i]]), float(f[i])


def display(book, credit):
    """For every topic, solve additive caps and rank-restricted caps broad to narrow."""
    caps = CAPS["word"]
    if not np.isfinite(credit).all() or credit.min() < 0:
        raise ValueError("Need nonnegative scores")
    broad = np.empty((len(caps), *credit.shape), bool)
    rank = np.empty_like(broad)
    for r in book.rows:
        c = book.words[r]
        for j in range(len(book.keys)):
            u = credit[r, j]

            def best(k, m, c=c, u=u):
                return add_best(u, c, k, m)[1]

            broad[:, r, j] = optimize(best, caps, len(c), "rank_reverse")
            ids = np.argsort(-u, kind="stable")
            active = np.ones(len(c), bool)
            for k in reversed(range(len(caps))):
                order = ids[active[ids]]
                active = ordered_view(order, c, [caps[k]])[0]
                rank[k, r, j] = active
    return broad, rank
