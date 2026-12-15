"""Price the upside of learning one document shared by many requests."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


def problem(p, k, weight):
    p = np.asarray(p, dtype="d")
    if p.ndim != 2 or min(p.shape) < 1 or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError("Invalid relevance means")
    m, n = p.shape
    k = np.broadcast_to(np.asarray(k), (m,))
    if k.dtype.kind not in "iu" or k.min() < 1 or k.max() > n:
        raise ValueError("Bad list depth")
    weight = np.broadcast_to(np.asarray(weight, dtype="d"), (m,))
    if weight.min() < 0 or not np.isfinite(weight).all():
        raise ValueError("Bad value weights")
    return p, k.astype(int), weight


def fee(cost, budget, n):
    cost = np.asarray(cost, dtype="d")
    if cost.shape != (n,) or not np.isfinite(cost).all() or cost.min() <= 0:
        raise ValueError("Require one positive price per item")
    if not np.isfinite(budget) or budget < 0:
        raise ValueError("Invalid budget")
    return cost


def hinge(p, t):
    return np.minimum(p * (1 - t), (1 - p) * t)


def critical(p, k):
    """Use a midpoint price that has no prior slack."""
    if np.all(k == k[0]):
        depth = k[0]
        if depth == p.shape[1]:
            return np.zeros(len(p))
        a = np.partition(-p, (depth - 1, depth), axis=1)
        return -0.5 * (a[:, depth - 1] + a[:, depth])
    a = np.column_stack((-np.sort(-p, axis=1), np.zeros(len(p))))
    i = np.arange(len(a))
    return np.where(k == p.shape[1], 0, (a[i, k - 1] + a[i, k]) / 2)


def values(p, k, weight=1):
    p, k, weight = problem(p, k, weight)
    t = critical(p, k)
    return t, (weight[:, None] * hinge(p, t[:, None])).sum(0)


@dataclass
class Certificate:
    prices: np.ndarray
    multiplier: float
    bound: float
    surplus: float


def evaluate(p, k, w, budget, weight, t, price):
    p, k, weight = problem(p, k, weight)
    w = fee(w, budget, p.shape[1])
    t = np.asarray(t, dtype="d")
    if (
        t.shape != (len(p),)
        or not np.isfinite(t).all()
        or t.min() < 0
        or t.max() > 1
        or not np.isfinite(price)
        or price < 0
    ):
        raise ValueError("Bad dual variables")
    prior = (-np.sort(-p, axis=1)).cumsum(1)[np.arange(len(p)), k - 1]
    slack = weight @ (k * t + np.maximum(0, p - t[:, None]).sum(1) - prior)
    opportunity = (weight[:, None] * hinge(p, t[:, None])).sum(0)
    bound = slack + price * budget + np.maximum(0, opportunity - price * w).sum()
    return Certificate(t, float(price), float(bound), float(slack))


def calculate(p, k, w, budget, weight=1, optimal=False):
    p, k, weight = problem(p, k, weight)
    m, n = p.shape
    w = fee(w, budget, n)
    if not optimal:
        t, value = values(p, k, weight)
        order = np.argsort(-value / w, kind="stable")
        cut = int(np.searchsorted(np.cumsum(w[order]), budget, side="right"))
        price = 0 if cut == n else value[order[cut]] / w[order[cut]]
        return evaluate(p, k, w, budget, weight, t, price)
    # Columns: m thresholds, one price, m*n hinges and n epigraphs.
    size = m * n
    pos = m + 1
    end = pos + size
    objective = np.r_[weight * k, budget, np.repeat(weight, n), np.ones(n)]
    ids = np.arange(size)
    col = ids % n
    row = ids // n
    doc = np.arange(n)
    r = np.r_[ids, ids, size + col, size + col, size + doc, size + doc]
    c = np.r_[row, pos + ids, row, pos + ids, np.full(n, m), end + doc]
    a = np.r_[-np.ones(2 * size), -p.ravel() * weight[row], -weight[row], -w, -np.ones(n)]
    matrix = coo_matrix((a, (r, c)), shape=(size + n, end + n)).tocsr()
    rhs = np.r_[-p.ravel(), -(weight @ p)]
    bounds = [(0.0, 1.0)] * m + [(0.0, None)] * (end + n - m)
    result = linprog(objective, A_ub=matrix, b_ub=rhs, bounds=bounds, method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    return evaluate(p, k, w, budget, weight, np.clip(result.x[:m], 0, 1), max(0, result.x[m]))


def spend(gains, costs, budget, paid):
    """Take a density prefix, excluding already-paid entries and zero upside."""
    gains = np.asarray(gains, dtype="d")
    if gains.ndim != 1 or gains.size == 0 or not np.isfinite(gains).all() or np.any(gains < 0):
        raise ValueError("Invalid marginal price")
    w = fee(costs, budget, gains.size)
    paid = np.asarray(paid)
    if paid.shape != gains.shape or paid.dtype != bool:
        raise ValueError("Bad ownership mask")
    eligible = np.flatnonzero(~paid & (gains > 0))
    order = eligible[np.argsort(-gains[eligible] / w[eligible], kind="stable")]
    count = int(np.searchsorted(np.cumsum(w[order]), budget, side="right"))
    return order[:count]
