"""From conditional hazards to the utility of a whole progressive prefix."""

import numpy as np
from scipy.special import expit

from .reading_budget import log_wait


def priority(prior, words, price=1.0):
    return prior.astype("d") - price * log_wait(words, 1024.0)


def prefix(prior, cost, width=64, price=1.0):
    if (
        prior.ndim != 2
        or cost.shape != prior.shape
        or not 1 <= width <= prior.shape[1]
        or not np.isfinite(prior).all()
    ):
        raise ValueError("Check shortlist")
    return np.argsort(-priority(prior, cost, price), axis=1, kind="stable")[:, :width]


def prefix_targets(bits, required):
    m = np.asarray(required).reshape(-1, 1)
    if (
        bits.ndim != 2
        or len(m) != len(bits)
        or m.min() < 1
        or m.max() > 4
        or bits.dtype.kind not in "ui"
    ):
        raise ValueError("Invalid address responses")
    count = np.bitwise_count(np.bitwise_or.accumulate(bits, axis=1))
    if (count > m).any():
        raise ValueError("Too many observed positions")
    return np.stack([count == m, count / m], axis=2).astype("d")


def conditional(target):
    x = np.asarray(target, "d")
    if x.ndim != 3 or not x.size or not np.isfinite(x).all() or x.max() > 1 or x.min() < 0:
        raise ValueError("Invalid probabilities")
    gains = np.diff(x, axis=1, prepend=0.0)
    if gains.min() < -1e-14:
        raise ValueError("Nonmonotone response")
    pending = 1.0 - x + gains
    return np.divide(gains, pending, where=pending > 0, out=np.zeros_like(x)), pending


def decode(x, law):
    v = np.clip(np.asarray(x, "d"), 0, 1)
    if v.ndim != 3 or not v.size or v.shape[2] != 2 or not np.isfinite(v).all():
        raise ValueError("Invalid costs")
    if law == "hazard":
        return 1 - np.cumprod(1 - v, axis=1)
    if law == "cdf":
        return np.maximum.accumulate(v, axis=1)
    if law == "gain":
        return np.minimum(1, v.cumsum(1))
    raise ValueError("Unknown estimator")


def cheap(prior, order, law="mass"):
    p = expit(np.asarray(prior, "d"))
    if law == "mass":
        return np.take_along_axis(p, order, axis=1).cumsum(1) / p.sum(1, keepdims=True).clip(
            min=1e-14
        )
    if law == "posterior":
        charge = np.logaddexp(0.0, np.asarray(prior, "d"))
        full = charge.sum(1, keepdims=True)
        a = np.take_along_axis(charge, order, axis=1).cumsum(1)
        den = -np.expm1(-full)
        # Exclude an empty target and avoid subtracting two numbers close to one.
        return np.exp(np.minimum(0.0, a - full)) * (-np.expm1(-a)) / den.clip(min=1e-14)
    raise ValueError("Unknown untrained rule")


def features(prior, cost, order, design):
    s = prior.astype("d")
    w = cost.astype("d")
    if s.shape != w.shape or design.shape[:2] != s.shape or len(order) != len(prior):
        raise ValueError("Wrong question dimensions")
    rank = np.broadcast_to(np.arange(order.shape[1]) + 1.0, order.shape)
    best = np.sort(-s, axis=1)[:, :12] * -1.0
    ix = (np.arange(len(s))[:, None], order)
    counts = w[ix]
    x = s[ix]
    z = priority(s, w)[ix]
    b = counts.cumsum(1)
    vals = [rank, np.log(rank), counts, b, counts / b, b / rank]
    for v in (x, z, expit(x)):
        head = v[:, :1]
        prev = np.column_stack([head, v[:, :-1]])
        after = np.column_stack([v[:, 1:], v[:, -1]])
        vals.extend((v, v - head, v - prev, v - after, v.cumsum(1) / rank))
    vals.extend((cheap(s, order), cheap(s, order, "posterior")))
    for v in (expit(s), np.exp(s - s.max(1, keepdims=True)), np.logaddexp(s, 0.0)):
        total = v.sum(1, keepdims=True)
        top = v[ix]
        before = top.cumsum(1) - top
        vals.extend(
            [
                np.broadcast_to(total, order.shape),
                before,
                total - before,
                total - before - top,
                top / np.maximum(total - before, 1e-10),
            ]
        )
    for col in best.T:
        vals.append(np.broadcast_to(col[:, None], order.shape))
    out = np.concatenate([np.stack(vals, axis=2), design[ix]], axis=2, dtype="f")
    if not np.isfinite(out).all():
        raise ValueError("Non-finite features")
    return out
