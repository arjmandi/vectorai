"""One optimal evidence order for multiple display sizes under a supplied posterior."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import roots_jacobi, roots_legendre


@dataclass
class Distribution:
    count: int
    weights: np.ndarray
    components: list
    degree: int


def distribution(n, mixture, components):
    """Each component is a pair of (global sentence indices, inclusion probabilities)."""
    weights = np.asarray(mixture, "d")
    if (
        len(components) != len(weights)
        or n < 2
        or np.any(weights < 0)
        or not np.isfinite(weights).all()
        or weights.sum() <= 0
    ):
        raise ValueError("Invalid mixture")
    deg = 0
    args = []
    for group in components:
        if len(group) != 2:
            raise ValueError("Two distinct titles are required")
        items = []
        used = set()
        for ids, p in group:
            ids = np.asarray(ids, dtype=int)
            p = np.asarray(p, dtype=float)
            if (
                p.ndim != 1
                or p.shape != ids.shape
                or not len(ids)
                or np.any((ids < 0) | (ids >= n))
                or len(np.unique(ids)) != len(ids)
                or used.intersection(ids)
                or not np.isfinite(p).all()
                or np.any((p <= 0) | (p >= 1))
            ):
                raise ValueError("Invalid event probabilities")
            used.update(ids)
            logzero = np.sum(np.log1p(-p))
            items.append((ids, p, np.exp(logzero), -np.expm1(logzero)))
        deg = max(deg, len(used))
        args.append(items)
    return Distribution(n, weights / weights.sum(), args, deg)


def field(record, x):
    """Expected indicator times x^M, and the total probability generating function."""
    x = np.asarray(x, "d")
    if x.ndim != 1 or not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
        raise ValueError("x must be in [0,1]")
    v = np.zeros((record.count, len(x)))
    f = np.zeros(len(x))
    for weight, group in zip(record.weights, record.components, strict=True):
        if not weight:
            continue
        parts = []
        for ids, p, zero, normalizer in group:
            entry = p[:, None] * x
            terms = (1.0 - p[:, None]) + entry
            prod = np.prod(terms, axis=0)
            total = (prod - zero) / normalizer
            each = entry / terms * (prod / normalizer)
            parts.append((ids, total, each))
        (a, p1, e1), (b, p2, e2) = parts
        f += weight * p1 * p2
        v[a] += weight * e1 * p2
        v[b] += weight * e2 * p1
    return v, f


@lru_cache(maxsize=256)
def rule(order, kind):
    if order < 1:
        raise ValueError("Order must be positive")
    if kind == "lower":
        x, w = roots_legendre(order)
        return (x + 1.0) / 2.0, w / 2.0
    if kind == "upper":
        if order == 1:
            return np.ones(1), np.ones(1)
        v, w = roots_jacobi(order - 1, 1, 0)
        x = (v + 1.0) / 2.0
        w = w / (4 * (1 - x))
        return np.r_[x, 1.0], np.r_[w, 1.0 - w.sum()]
    raise ValueError(kind)


def contributions(record, k=8, order=None, kind="lower"):
    """Rows are candidate sentences. Columns are different display sizes."""
    k = min(record.count, k)
    if k < 1:
        raise ValueError(k)
    if order is None:
        order = (record.degree + k + 1) // 2
    x, w = rule(order, kind)
    return field(record, x)[0] @ ((2 * w[:, None]) * x[:, None] ** np.arange(k))


def coefficients(record):
    """Direct discrete reference. Coefficient m is Pr(sentence included and total count m)."""
    out = np.zeros((record.count, record.degree + 1))
    for weight, group in zip(record.weights, record.components, strict=True):
        if not weight:
            continue
        info = []
        for ids, p, _zero, z in group:
            polys = [np.array([1 - a, a]) for a in p]
            pre = [np.array([1.0])]
            for v in polys:
                pre.append(np.convolve(pre[-1], v))
            post = [np.array([1.0])]
            for v in polys[::-1]:
                post.append(np.convolve(post[-1], v))
            total = pre[-1].copy() / z
            total[0] = 0
            singles = [
                np.r_[0.0, np.convolve(pre[i], post[len(p) - 1 - i]) * a / z]
                for i, a in enumerate(p)
            ]
            info.append((ids, total, singles))
        for j in [0, 1]:
            ids, _, vals = info[j]
            for t, v in zip(ids, vals, strict=True):
                a = np.convolve(v, info[1 - j][1])
                out[t, : len(a)] += weight * a
    return out


def direct(record, k=8):
    k = min(record.count, k)
    return coefficients(record) @ (
        2.0 / (np.arange(record.degree + 1)[:, None] + np.arange(1, k + 1)[None, :])
    )


def order_matrix(v, importance=None):
    if importance is not None:
        w = np.asarray(importance, float)
        if w.shape != (v.shape[1],) or np.any(w < 0):
            raise ValueError("One nonnegative weight per level")
        v = v * w[None, :]
    return np.cumsum(v[:, ::-1], axis=1)[:, ::-1]


def optimum(matrix):
    if matrix.shape[1] > matrix.shape[0] or not np.isfinite(matrix).all():
        raise ValueError("Invalid assignment")
    _, col = linear_sum_assignment(matrix.T, maximize=True)
    return col


def path_value(v, order):
    k = np.arange(v.shape[1])
    return np.cumsum(v[order], axis=0)[k, k]


def independent(v):
    seq = np.argsort(-v, axis=0, kind="stable")
    return [seq[: k + 1, k] for k in range(v.shape[1])]


def certificate(low, high, guard=2.0e-11, importance=None):
    """Worst case for a proposed matching sets its own edges low and every other edge high."""
    if low.shape != high.shape or np.any(low > high + guard):
        raise ValueError("Inconsistent score bounds")
    a = order_matrix(low, importance)
    b = order_matrix(high, importance)
    w = optimum(a)
    k = np.arange(len(w))
    # Account for an empirical numerical guard on each independently bounded term.
    worst = b + guard * len(w)
    worst[w, k] = a[w, k] - guard * len(w)
    if np.array_equal(w, optimum(worst)):
        return w
    return None


@dataclass
class Result:
    order: np.ndarray
    certified: bool
    nodes: int
    stages: int
    last: int


def solve(record, k=8, orders=(2, 4, 8), importance=None):
    k = min(k, record.count)
    exact = (record.degree + k + 1) // 2
    cost = 0
    stages = 0
    for degree in orders:
        if degree >= exact:
            break
        lo = contributions(record, k, degree, "lower")
        hi = contributions(record, k, degree, "upper")
        cost += 2 * degree
        stages += 1
        w = certificate(lo, hi, importance=importance)
        if w is not None:
            return Result(w, True, cost, stages, degree)
    w = optimum(order_matrix(contributions(record, k), importance))
    return Result(w, False, cost + exact, stages + 1, exact)
