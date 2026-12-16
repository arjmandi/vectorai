"""Price complete generation calls. All scores and changes are in fractional F1 units."""

import numpy as np

from .jury import choose

CUTS = np.array([0.0, 0.001, 0.003, 0.005, 0.01, 0.02, 0.05])
PRICES = (0.0, 0.0005, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05)
PRIMARY = {"found": 0.003, "given": 0.01}
RULES = ("weighted", "ordinary", "separate", "constant")
ROOTS = ("option", "commit", "posted", "threshold", "jump")
# Column zero is stop. Each other column prices a continuation after the compulsory first answer.
STOP, SKIP, MIDDLE, ALL = range(4)
OPTIONS = 4 + len(CUTS)
LIMIT = 0.05


def ratio(a, b):
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("Invalid threshold inputs")
    return np.clip(a / np.maximum(b, 0.1), -1, 1)


def area(change, seconds, forecast, limit=LIMIT):
    """Mean loss over prices relative to a decision given the realized future."""
    z, c, h = np.broadcast_arrays(change, seconds, forecast)
    if (
        not limit > 0
        or not np.isfinite(limit)
        or not np.isfinite(z + c + h).all()
        or np.any(c <= 0)
    ):
        raise ValueError("Invalid value of information")
    v = np.clip(z / c, 0, limit)
    h = np.clip(h, 0, limit)
    x = (v - h) * (z - 0.5 * c * (v + h)) / limit
    if np.min(x) < -1.0e-12:
        raise ArithmeticError("Clairvoyance lost value")
    return np.maximum(x, 0)


def resolve(score, membership):
    """Last maximizer among the already purchased answers."""
    m = np.asarray(membership, bool)
    if m.ndim != 2 or score.shape != m.shape or not m.any(1).all():
        raise ValueError("Missing display")
    if not np.isfinite(score[m]).all() or np.any((score[m] < 0) | (score[m] > 1)):
        raise ValueError("Invalid visible score")
    return choose(np.where(m, score, -1.0))


def gains(score, y):
    if score.shape != y.shape or y.ndim != 2 or y.shape[1] != 3 or not np.isfinite(y).all():
        raise ValueError("Expected complete three-view observations")
    i = np.arange(len(y))

    def val(code):
        mask = (code >> np.arange(3)) & 1
        return y[i, resolve(score, np.broadcast_to(mask, y.shape))]

    ab = val(3)
    return np.column_stack([ab - y[:, 0], val(5) - y[:, 0], val(7) - ab])


def lines(delta, time, threshold):
    """Out-of-sample training labels, with a threshold based only on calls A and B."""
    n = len(delta)
    if (
        delta.shape != (n, 3)
        or time.shape != delta.shape
        or threshold.shape != (n,)
        or not np.isfinite(delta + time).all()
        or np.any(time <= 0)
        or not np.isfinite(threshold).all()
    ):
        raise ValueError("Invalid line outcomes")
    b, c, d = delta.T
    z = np.zeros((n, OPTIONS, 2))
    z[:, SKIP] = np.column_stack([c, time[:, 2]])
    z[:, MIDDLE] = np.column_stack([b, time[:, 1]])
    z[:, ALL] = np.column_stack([b + d, time[:, 1] + time[:, 2]])
    take = threshold[:, None] > CUTS
    z[:, 4:, 0] = b[:, None] + take * d[:, None]
    z[:, 4:, 1] = time[:, 1, None] + take * time[:, 2, None]
    return z


def price(value, p, mode):
    x = np.asarray(value)
    if (
        x.ndim != 3
        or x.shape[1:] != (OPTIONS, 2)
        or not np.isfinite(x).all()
        or not np.isfinite(p)
        or p < 0
        or np.any(x[:, 0] != 0)
        or np.any(x[:, :, 1] < 0)
    ):
        raise ValueError("Invalid price menu")
    ids = np.arange(OPTIONS)
    if mode == "commit":
        ids = ids[:4]
    elif mode == "posted":
        ids = np.array([STOP, SKIP, 4 + int(np.argmin(np.round(np.abs(CUTS - p), 12)))])
    elif mode != "option":
        raise ValueError("Invalid opening method")
    g, c = x[:, ids, 0], x[:, ids, 1]
    u = g - c * p
    earliest = np.where(u == u.max(1, keepdims=True), c, np.inf).argmin(1)
    return ids[earliest]


def tune(scores, observed, p):
    """Best fixed follow-up below a training score. Consume whole tied groups."""
    if (
        scores.ndim != 1
        or observed.shape != (len(scores), OPTIONS, 2)
        or not len(scores)
        or not np.isfinite(observed).all()
        or not np.isfinite(scores).all()
        or np.any((scores < 0) | (scores > 1))
        or p < 0
    ):
        raise ValueError("Check tuning rows")
    i = np.argsort(scores, kind="stable")
    f = scores[i]
    end = np.flatnonzero(np.r_[f[1:] != f[:-1], True])
    total = np.cumsum(observed[i, :4], axis=0)[end]
    # Score <= cutoff implements a strict inequality at the next representable score.
    z = np.concatenate([np.zeros((1, 4, 2)), total], axis=0)
    g, c = z[:, :, 0], z[:, :, 1]
    u = g - p * c
    k, j = np.unravel_index(np.where(u == u.max(), c, np.inf).argmin(), u.shape)
    return (np.nextafter(f[end[k - 1]], np.inf) if k else -1.0), int(j)
