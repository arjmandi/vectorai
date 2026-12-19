"""Projection on laws of one observed minimal interval, with a global optimality check."""

from dataclasses import dataclass

import numpy as np

from .guten import check


def project(x):
    """Euclidean projection onto nonnegative vectors with total at most one."""
    v = np.maximum(np.asarray(x, dtype="d"), 0.0)
    if v.sum() <= 1.0:
        return v
    # Centering removes the common part of long nearly constant vectors. Compute
    # the threshold on the proposed active face again with a pairwise sum.
    peak = v.max()
    d = v - peak
    w = np.sort(d[(v > 0) & (d > -1)])[::-1]
    k = 1 + int(np.argmax((w.cumsum() - 1.0) / np.arange(1, len(w) + 1)))
    h = (w[:k].sum() - 1.0) / k
    u = np.maximum(d - h, 0.0)
    # Correct small mass errors on the active coordinates. Clipping can drop
    # a boundary coordinate, so check the budget again after the correction.
    live = u > 0
    u[live] += (1.0 - u.sum()) / live.sum()
    np.maximum(u, 0.0, out=u)
    total = u.sum()
    if total > 1.0:
        u /= total + 8 * np.finfo("d").eps
    return u


@dataclass(frozen=True)
class Intervals:
    pairs: np.ndarray
    left: np.ndarray
    right: np.ndarray
    both: np.ndarray
    blocks: tuple

    @classmethod
    def make(cls, pairs):
        q = np.asarray(pairs)
        check(q.ndim == 2 and q.shape[1] == 2 and q.dtype.kind in "iu" and len(q) > 0)
        check(q.min() >= 0 and q.max() <= np.iinfo("i8").max)
        q = q.astype("i8", copy=False)
        lengths = q[:, 1] - q[:, 0]
        check(lengths.min() > 0 and lengths.max() <= len(q))
        lookup = {tuple(r): i for i, r in enumerate(q.tolist())}
        check(len(lookup) == len(q))
        a = np.full((3, len(q)), len(q), "i8")
        for (u, v), i in lookup.items():
            if v - u >= 2:
                check((u + 1, v) in lookup and (u, v - 1) in lookup)
                a[0, i] = lookup[u + 1, v]
                a[1, i] = lookup[u, v - 1]
            if v - u >= 3:
                check((u + 1, v - 1) in lookup)
                a[2, i] = lookup[u + 1, v - 1]
        blocks = tuple(np.flatnonzero(lengths == j) for j in range(1, int(lengths.max()) + 1))
        check(all(len(x) > 0 for x in blocks))
        return cls(q, *a, blocks)

    def lift(self, x):
        check(x.shape == (len(self.pairs),))
        z = np.empty(len(x) + 1, "d")
        z[-1] = 0
        z[:-1] = x
        return z

    def cdf(self, p):
        z = self.lift(p)
        for t in self.blocks[1:]:
            z[t] += z[self.left[t]] + z[self.right[t]] - z[self.both[t]]
        return z[:-1]

    def transpose(self, x):
        z = self.lift(x)
        for j in range(len(self.blocks) - 1, 0, -1):
            t = self.blocks[j]
            z[self.left[t]] += z[t]
            z[self.right[t]] += z[t]
            if j > 1:
                z[self.both[t]] -= z[t]
        return z[:-1]

    def inverse(self, u):
        z = self.lift(u)
        return z[:-1] - z[self.left] - z[self.right] + z[self.both]

    def bounds(self, beta):
        d = len(self.blocks)
        return 1 / 16 + beta, (d * (d + 1) // 2) ** 2 + beta

    def face(self, a, s, beta):
        """Columns of A restricted to a proposed support. Works for exact and slack budgets."""
        lft, rgt = self.pairs.T
        x = ((lft[:, None] <= lft[s]) & (rgt[s] <= rgt[:, None])).astype("d")
        gram = x.T @ x
        gram.flat[:: len(s) + 1] += beta
        rhs = np.column_stack([a[s], np.ones(len(s))])
        v, w = np.linalg.solve(gram, rhs).T
        p = v - w * max(0.0, (v.sum() - 1.0) / w.sum())
        y = np.zeros_like(a)
        y[s] = p
        return project(y)


@dataclass(frozen=True)
class Result:
    p: np.ndarray
    u: np.ndarray
    gap: float
    objective: float
    steps: int
    faces: int

    def bound(self, beta):
        return np.sqrt(self.gap / (1 / 16 + beta))


def evaluate(spec, y, p, r=None, beta=0.0):
    check(y.shape == p.shape and beta >= 0 and (beta == 0 or r is not None))
    z = spec.cdf(p)
    resid = z - y
    gradient = spec.transpose(resid)
    error = resid @ resid
    if beta > 0:
        q = p - r
        gradient += beta * q
        error += beta * (q @ q)
    gap = p @ gradient - min(0.0, gradient.min())
    check(p.min() >= 0 and p.sum() <= 1 + 1e-10 and gap >= -1e-10)
    return z, gradient, float(max(gap, 0.0)), float(0.5 * error)


def solve(spec, y, r=None, beta=0.0, tol=1e-10, limit=5000, face_limit=96):
    check(np.isfinite(y).all() and (r is None or (np.isfinite(r).all() and r.shape == y.shape)))
    check(beta >= 0 and tol >= 0 and limit >= 0 and (beta == 0 or r is not None))
    lower, upper = spec.bounds(beta)
    mu = (np.sqrt(upper) - np.sqrt(lower)) / (np.sqrt(upper) + np.sqrt(lower))
    a = spec.transpose(y)
    if beta:
        a += beta * r
    p = project(spec.inverse(y))
    w = p
    nfaces = 0
    last = None
    for j in range(limit + 1):
        if j == 0 or j % 4 == 0 or j == limit:
            u, grad, gap, cost = evaluate(spec, y, p, r, beta)
            if gap <= tol:
                return Result(p, u, gap, cost, j, nfaces)
            support = np.flatnonzero(p > 0.0)
            if (
                0 < len(support) <= face_limit
                and len(support) * len(y) <= 1_000_000
                and (last is None or not np.array_equal(last, support))
            ):
                candidate = spec.face(a, support, beta)
                nfaces += 1
                last = support
                v, _, err, fval = evaluate(spec, y, candidate, r, beta)
                if err <= tol:
                    return Result(candidate, v, err, fval, j, nfaces)
            if j == limit:
                return Result(p, u, gap, cost, j, nfaces)
        g = spec.transpose(spec.cdf(w)) + beta * w - a
        next_p = project(w - g / upper)
        w = next_p + mu * (next_p - p)
        p = next_p
    raise AssertionError
