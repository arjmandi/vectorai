"""Fixed versus adaptive prices. Keep hits and work together on each sampled book."""

import numpy as np

from .guten import check
from .guten_acquire import NAMES


def choose(hits, positions):
    # All three levels and all questions, including impossible targets.
    check(hits.shape == positions.shape + (3,) and hits.dtype == bool and hits.ndim == 4)
    check(hits.shape[2] == len(NAMES) and positions.dtype.kind in "iu" and (positions >= 0).all())
    total = hits.sum((0, 1, 3))
    price = positions.sum((0, 1))
    n = 3 * hits.shape[0] * hits.shape[1]
    viable = np.flatnonzero((total[-1] - total) * 200 <= n)
    j = min(viable, key=lambda i: (int(price[i]), -int(total[i]), i))
    return dict(
        cap=NAMES[j], hits=int(total[j]), full=int(total[-1]), displays=n, positions=int(price[j])
    )


def frontier(price, credit, limit):
    """Batch of exact linear programs with one budget and arbitrary order of the points.

    Return the optimal expected credit, its two endpoints and the share of the dearer one.
    Also consider a feasible singleton even when the optimum leaves budget unused.
    """
    x, y, v = (np.asarray(a, "d") for a in (price, credit, limit))
    check(x.ndim == y.ndim == 2 and x.shape == y.shape and v.shape == (len(x),))
    check(np.isfinite(x).all() and (x >= 0).all() and np.isfinite(y).all() and np.isfinite(v).all())
    legal = x <= v[:, None]
    check(legal.any(1).all())
    i = np.arange(len(x))
    a = np.argmax(np.where(legal, y, -np.inf), axis=1)
    b = a.copy()
    p = np.zeros(len(v))
    best = y[i, a].copy()
    expensive = ~legal
    possible = (expensive & (y > best[:, None])).any(0)
    if possible.any():
        expensive = expensive[:, possible]
        options = np.flatnonzero(possible)
        hi = x[:, options]
        reward = y[:, options]
        for j in np.flatnonzero((x < v[:, None]).any(0)):
            ok = (v > x[:, j])[:, None] & expensive
            if not ok.any():
                continue
            prob = np.divide(
                (v - x[:, j])[:, None], hi - x[:, j, None], out=np.zeros_like(hi), where=ok
            )
            z = y[:, j, None] + prob * (reward - y[:, j, None])
            z[~ok] = -np.inf
            k = z.argmax(1)
            better = i[z[i, k] > best]
            a[better] = j
            b[better] = options[k[better]]
            p[better] = prob[better, k[better]]
            best[better] = z[better, k[better]]
    check(((0 <= p) & (p <= 1)).all())
    check(((1 - p) * x[i, a] + p * x[i, b] <= v + np.maximum(1, v) * 1e-12).all())
    check(np.allclose((1 - p) * y[i, a] + p * y[i, b], best, rtol=1e-12, atol=1e-12))
    return best, a, b, p


def price_draws(seed, size, n):
    # Draw once per book, first row is the actual sample.
    return np.vstack(
        (np.ones(n), np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=size))
    )


def interval(v):
    a = np.asarray(v)
    check(a.ndim == 1 and len(v) > 1 and np.isfinite(a).all())
    lo, hi = np.quantile(a[1:], [0.025, 0.975])
    return a[0], lo, hi
