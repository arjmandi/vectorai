"""Whole-path interpolation, evidence value and fixed-menu inspection.

Computations at serving time use only predictions and public word charges.
The path state is one pair of conditional logits for each location and topic.
"""

import numpy as np
from scipy.special import expit, logit

from .native import extension
from .show_evidence import CAPS, many, solve_chain

KEYS = ("p", "q", "prob", "score", "raw", "positive", "mentioned", "guess")
PER_DOCUMENT = ("positive", "mentioned", "guess")
COSTS = CAPS["word"]
SPLITS = [f"cut_{m}_{s}" for m in (35, 45, 50, 55, 65) for s in (35, 50, 65)] + ["left", "right"]


def field(p, q, u, v, t, local=False):
    """Conditional logits, their derivatives, log partition and its derivative."""
    a, z = extension("opinion_law").blend(p, q, u, v, t, local)
    return a[:2], a[2:], z[0], z[1]


def integrate(p, q, u, v, t, mode="global", steps=0):
    """Analytic tilted coordinates or integration of the same velocities."""
    if mode not in ("global", "local", "independent", "midpoint", "gauss"):
        raise ValueError(mode)
    if not np.isfinite(t) or t < 0 or t > 1 or int(steps) != steps or steps < 0:
        raise ValueError("Invalid endpoint or field spacing")
    args = (p, q, u, v)
    if not steps:
        a = field(*args, t, mode == "local")[0]
    else:
        if mode == "local":
            raise ValueError("Local logit interpolation is already affine")
        a = logit(np.stack([p, q]))
        h = t / steps
        if mode == "gauss":
            x, w = np.polynomial.legendre.leggauss(steps)
            nodes = zip(t * (1 + x) / 2, t * w / 2, strict=True)
        else:
            nodes = (((i + (0.5 if mode == "midpoint" else 0.0)) * h, h) for i in range(steps))
        for time, weight in nodes:
            a += weight * field(*args, time)[1]
    # The log odds ratios interpolate linearly. Only roundoff can reverse them.
    if not np.isfinite(a).all() or np.max(a[0] - a[1]) > 1.0e-9:
        raise ArithmeticError("Path left the attractive family")
    x, y = np.clip(expit(a), 1.0e-14, 1 - 1.0e-14)
    y = np.maximum(x, y)
    m = np.empty_like(x)
    m[0] = x[0]
    for i in range(1, len(x)):
        m[i] = x[i] + (y[i] - x[i]) * m[i - 1]
    return (m, m, m) if mode == "independent" else (x, y, m)


def decision(x, code, left, right, active=None):
    if active is None:
        active = np.ones_like(left["guess"], bool)
    result = left["guess"].copy()
    if code in ("left", "right"):
        if code == "right":
            result[active] = right["guess"][active]
    else:
        if code not in SPLITS:
            raise ValueError(code)
        _, m, s = code.split("_")
        result[active] = np.where(
            x["mentioned"][active] < int(m) / 100,
            0,
            np.where(x["positive"][active] >= int(s) / 100, 1, 2),
        )
    return result


def choose(book, left, right, active):
    """Copy the observed branch only. Missing specialist values may be NaN."""
    spans = np.repeat(active, np.diff(book.ptr), axis=0)
    out = {}
    for k in KEYS:
        use = active if k in PER_DOCUMENT else spans
        out[k] = left[k].copy()
        out[k][use] = right[k][use]
    return out


def blend(book, left, right, alpha, code="cut_50_50", mode="global", steps=0, active=None):
    """Blend the specialist at purchased coordinates and retain first elsewhere."""
    if active is None:
        active = np.ones_like(left["guess"], bool)
    if active.shape != left["guess"].shape or active.dtype != bool or not 0 <= alpha <= 1:
        raise ValueError("Invalid selection")
    if mode not in ("global", "local", "independent", "midpoint", "gauss"):
        raise ValueError(mode)
    if alpha in (0.0, 1.0) and not steps:
        x = choose(book, left, right, active) if alpha else {k: left[k].copy() for k in KEYS}
        if mode == "independent":
            for k in ("p", "q"):
                x[k] = choose(book, x, {**x, k: x["prob"]}, active)[k]
    else:
        x = {k: left[k].copy() for k in KEYS}
        for k in ("mentioned", "positive"):
            x[k][active] = expit(
                (1 - alpha) * logit(left[k][active]) + alpha * logit(right[k][active])
            )
        for i, r in enumerate(book.rows):
            j = np.flatnonzero(active[i])
            if not len(j):
                continue
            args = [v[key][r, j] for v in (left, right) for key in ("p", "q")]
            p, q, m = integrate(*args, alpha, mode, steps)
            x["p"][r, j], x["q"][r, j], x["prob"][r, j] = p, q, m
            x["raw"][r, j] = x["score"][r, j] = logit(m)
    x["guess"] = decision(x, code, left, right, active)
    return x


def show(book, x, earlier=None, active=None):
    if earlier is None and active is None:
        return many(book, x, "chain_reverse", "word")
    if earlier is None or active is None:
        raise ValueError("Expected first mask and paid coordinates")
    a = earlier.copy()
    for i, j in zip(*active.nonzero(), strict=True):
        r = book.rows[i]
        a[:, r, j] = solve_chain(x["p"][r, j], x["q"][r, j], book.words[r], COSTS, "chain_reverse")
    return a


def attainable(p, q, price, caps, visible):
    """Return conditional fit, conditional success and unconditional presence."""
    return extension("opinion_law").attainable(p, q, price, caps, visible)


def inspect(book, x, views):
    data = [attainable(x["p"][r], x["q"][r], book.words[r], COSTS, views[:, r]) for r in book.rows]
    k, f, z = (np.stack(parts) for parts in zip(*data, strict=True))
    s = x["positive"]
    sign = x["guess"]
    m = x["mentioned"]
    e = m * np.where(sign == 1, s, 1 - s)
    current = np.where(sign == 0, 1 - m, e * f.mean(1))
    ceiling = 1 - m + m * k.mean(1)
    if np.min(ceiling - current) < -1.0e-9:
        raise ArithmeticError("Current display above clairvoyant ceiling")
    return dict(
        fit=k,
        complete=f,
        presence=z,
        current=current,
        ceiling=ceiling,
        value=np.maximum(0.0, ceiling - current),
    )
