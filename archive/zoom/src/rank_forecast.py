"""Conditional risk that the full reader's choice is at an uninspected site."""

import numpy as np
from scipy.special import expit

from .contest import group, variables
from .opportunity import information
from .rank_motion import crossings, mask_for, priority

ORDERS = ("leader", "bare", "steep", "loss", "income", "rare")
HEADS = ("winner", "path", "gold", "three", "five", "mass3", "mass5")
POINTS = (1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
WEIGHT = (0, 1, 3, 7)


def opening(a):
    earlier = priority(a["prior"], a["head"])
    return np.argsort(-earlier, axis=1, kind="stable")


def signal(z):
    return z[..., 2].astype("d") - 0.5 * z[..., 3]


def observations(a, order, raw=None):
    """For each competitor, include only quantities the opening actually provided."""
    n, m = order.shape
    i, j = np.nonzero(np.ones_like(order[:, 1:]))
    j = order[i, j + 1]
    first = order[:, 0]
    h = first[i]
    x, _ = information(a, 8)
    p = a["prior"]
    y = priority(p, a["head"])
    words = a["initial"]
    last = a["last"]
    core = np.column_stack(
        [
            p[i, j] - p[i, h],
            y[i, j] - y[i, h],
            words[i, j] == words[i, h],
            last[i, j] == last[i, h],
            a["lengths"][i, j] / a["lengths"][i, h],
        ]
    )
    base = [x[i, j], x[i, h], core]
    if raw is not None:
        if raw.shape != (n, 5) or not np.isfinite(raw).all():
            raise ValueError("Check opening observations")
        k = np.arange(n)
        left0, r = a["starts"][k, first], a["ends"][k, first]
        left, right, peak, null, gap = raw.T
        strength = signal(raw)
        overlap = np.maximum(0.0, np.minimum(r, right) - np.maximum(left0, left))
        v = np.column_stack(
            [
                strength,
                peak,
                null,
                gap,
                right - left,
                left == left0,
                right == r,
                overlap / np.maximum(r - left0, right - left),
            ]
        )
        base.extend([v[i], p[i, h] + 1.5 * strength[i] - p[i, j]])
    return i, j, np.ascontiguousarray(np.column_stack(base), dtype="f")


def possible(a, known, reader, levels=16):
    t, centers = reader
    n, m = a["prior"].shape
    site = np.flatnonzero(~known)
    left = variables(a)[:, :, 3].reshape(n * m, -1)[site]
    p = np.zeros((n * m, 48))
    if len(left):
        p[np.ix_(site, t.classes_.astype(int))] = t.predict_proba(left, thread_count=2)
    p[known.ravel(), 0] = 1.0
    return group(centers, p.reshape(n, m, 16, 3), a["prior"], levels)


def law(a, order, reply, teacher, path=True):
    n, m = order.shape
    known = np.zeros((n, m), bool)
    known[np.arange(n), order[:, 0]] = True
    x = possible(a, known, teacher)
    x.scores[known] = (a["prior"][known] + 1.5 * signal(reply))[:, None]
    return crossings(x.scores, x.weights, 2 * a["head"][:, :, 2], path)


def trees(a, order, reply, models):
    forecast = {}
    n, m = order.shape
    for use, prefix in ((False, "blind"), (True, "response")):
        selected = [k for k in models if k.startswith(prefix + "_")]
        if not selected:
            continue
        i, j, x = observations(a, order, reply if use else None)
        for k in selected:
            y = models[k].predict(x, prediction_type="RawFormulaVal", thread_count=2)
            v = np.zeros((n, m))
            v[i, j] = expit(y)
            forecast[k] = v
    return forecast


def direct(a, order, reply):
    n, m = order.shape
    p = a["prior"]
    y = priority(p, a["head"])
    z = signal(reply)[:, None]
    first = order[:, 0]
    i = np.arange(n)
    gap = y - y[i, first, None]
    margin = (y[i, first] - y[i, order[:, 1]])[:, None]
    rank = np.argsort(order, axis=1)
    # Strictly decreasing tie priority in the frozen cheap order for the simple gates.
    tiny = (m - rank) * 1e-12
    return dict(
        leader=1 / (1 + rank),
        bare=expit(gap),
        steep=expit(gap - margin),
        loss=expit(-z * 0.25) + tiny,
        income=expit(gap - 0.5 * z),
        rare=expit(-0.5 * z - 0.5 * margin) + tiny,
    )


def budget(v, order, w, points, groups, minimum=1):
    m = order.shape[1]
    tag = (np.arange(m) >= 3).astype(float) + (np.argsort(order, axis=1) >= 3)
    return mask_for(v * (1.0 + w * tag), order[:, 0], points, groups, minimum)
