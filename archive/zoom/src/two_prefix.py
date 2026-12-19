"""Exact shape of the joint-review optimizer, with a floating-point evaluation in log space."""

import math

import numpy as np


def optimize(old, bought, costs, price, opening=0.0):
    """Return a boolean purchase mask maximizing product reliability minus total charge.

    Individual costs must be positive. Empty and nonempty actions pay different opening
    costs. Work is O(n log n) for sorting, followed by two O(n) scans. See THEORY §316.
    """
    p, q, c = [np.asarray(v, dtype=float) for v in (old, bought, costs)]
    if not (p.ndim == 1 and p.shape == q.shape == c.shape):
        raise ValueError("Require one-dimensional arrays of the same size")
    if not (0 <= price < np.inf and 0 <= opening < np.inf):
        raise ValueError("Invalid unit price or opening cost")
    if not (np.all((0 <= p) & (p <= 1)) and np.all((0 <= q) & (q <= 1))):
        raise ValueError("Invalid probabilities")
    if not np.all((0 < c) & (c < np.inf)):
        raise ValueError("Invalid costs")
    no = np.zeros(len(c), bool)
    required = p == 0
    if np.any(required & (q == 0)):
        return no
    if price == 0:
        return q > p
    if not np.isfinite(opening + c.sum()):
        raise OverflowError("Cost exceeds floating-point range")
    ids = np.flatnonzero((q > p) & ~required)
    if not len(ids) and not required.any():
        return no
    # Positive log gains. log1p preserves tiny differences between similar probabilities.
    with np.errstate(over="ignore"):
        gains = np.log1p((q[ids] - p[ids]) / p[ids])
    bad = ~np.isfinite(gains)
    if bad.any():
        gains[bad] = np.log(q[ids[bad]]) - np.log(p[ids[bad]])
    rank = np.argsort(np.log(c[ids]) - np.log(gains), kind="stable")
    offered = ids[rank]
    total = np.log(np.maximum(p, q)).sum()
    lost = np.concatenate((np.cumsum(gains[rank][::-1])[::-1], [0.0]))
    # Compare every prefix, including the mandatory bundle, with doing nothing.
    worth = total - lost
    base = opening + c[required].sum()
    payment = base + np.concatenate(([0.0], np.cumsum(c[offered])))
    if not required.any():
        worth[0] = -np.inf
        inc = np.cumsum(gains[rank])
        worth[1:] += np.log(-np.expm1(-inc))
    with np.errstate(divide="ignore"):
        ln_cost = math.log(price) + np.log(payment)
    positive = np.flatnonzero(worth > ln_cost)
    if not len(positive):
        return no
    left = worth[positive]
    after = left + np.log(-np.expm1(ln_cost[positive] - left))
    end = int(positive[after.argmax()])
    decision = required.copy()
    decision[offered[:end]] = True
    return decision
