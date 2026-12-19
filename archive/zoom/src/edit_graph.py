"""Learned edit differences on a graph of alternative excerpts.

A graph has a small clique of anchors. Every other vertex is joined to each
anchor. Edge (i, j) measures the value at j minus the value at i. A zero mean
fixes the additive constant. Deciding a path does not need this constant.
"""

from dataclasses import dataclass

import numpy as np


def indicator(vertices, n):
    x = np.zeros((len(vertices), n), bool)
    for i, ids in enumerate(vertices):
        x[i, list(ids)] = True
    return x


def neighbors(a, b):
    # Rows of a contained in columns of b. Use floating point BLAS for dense
    # incidence matrices. At the text lengths used here counts are exact.
    x = np.asarray(a, dtype="f")
    y = np.asarray(b, dtype="f")
    if x.shape[1] >= 2**24:
        raise ValueError("Too many addresses")
    return (x @ y.T) == x.sum(1, keepdims=True)


@dataclass(frozen=True)
class Paths:
    left: np.ndarray
    right: np.ndarray

    @classmethod
    def from_indicators(cls, states):
        a, b, c = states
        return cls(neighbors(a, b), neighbors(b, c))

    def __post_init__(self):
        if (
            self.left.ndim != 2
            or self.right.ndim != 2
            or self.left.dtype != bool
            or self.right.dtype != bool
            or self.left.shape[1] != self.right.shape[0]
            or not (self.left.any(0) & self.right.any(1)).any()
        ):
            raise ValueError("No compatible path or invalid adjacency")

    @property
    def size(self):
        return self.left.shape[0], self.left.shape[1], self.right.shape[1]

    @property
    def count(self):
        return int(self.left.sum(0) @ self.right.sum(1))

    def best(self, score, free=False):
        a, b, c = (np.asarray(s, dtype=float) for s in score)
        if any(
            s.shape != (n,) or not np.isfinite(s).all()
            for n, s in zip(self.size, (a, b, c), strict=True)
        ):
            raise ValueError("Expected finite scores")
        if free:
            return tuple(int(np.argmax(s)) for s in (a, b, c))
        u = np.where(self.left, a[:, None], -np.inf)
        v = np.where(self.right, c[None, :], -np.inf)
        p = int((u.max(0) + b + v.max(1)).argmax())
        return int(u[:, p].argmax()), p, int(v[p].argmax())

    def value(self, scores, path):
        return sum(float(s[k]) for s, k in zip(scores, path, strict=True))


@dataclass(frozen=True)
class Comparison:
    n: int
    anchors: np.ndarray
    i: np.ndarray
    j: np.ndarray
    w: np.ndarray

    @classmethod
    def make(cls, n, anchors, w=None):
        a = np.asarray(anchors)
        if (
            not isinstance(n, (int, np.integer))
            or n < 1
            or a.ndim != 1
            or not a.size
            or a.dtype.kind not in "ui"
            or len(np.unique(a)) < len(a)
            or a.min() < 0
            or a.max() >= n
        ):
            raise ValueError("Invalid anchors")
        seen = np.ones(n, bool)
        source = []
        dest = []
        for k in a:
            seen[k] = False
            target = np.flatnonzero(seen)
            source.append(np.full(len(target), k, dtype=int))
            dest.append(target)
        i, j = np.concatenate(source), np.concatenate(dest)
        weights = np.ones(len(i)) if w is None else np.asarray(w, dtype=float)
        if weights.shape != i.shape or not np.isfinite(weights).all() or np.any(weights <= 0):
            raise ValueError("Expected one positive weight per undirected edge")
        return cls(int(n), a.astype(int), i, j, weights)

    @property
    def m(self):
        return len(self.i)

    @property
    def degree(self):
        return np.bincount(self.i, self.w, minlength=self.n) + np.bincount(
            self.j, self.w, minlength=self.n
        )

    def changes(self, s):
        x = np.asarray(s, float)
        if x.ndim not in (1, 2) or len(x) != self.n:
            raise ValueError("Expected one value per vertex")
        return x[self.j] - x[self.i]

    def divergence(self, d):
        v = np.asarray(d, float)
        if v.shape != (self.m,) or not np.isfinite(v).all():
            raise ValueError("Expected one finite reading per edge")
        y = self.w * v
        return np.bincount(self.j, y, minlength=self.n) - np.bincount(self.i, y, minlength=self.n)

    def matrix(self):
        x = np.diag(self.degree)
        x[self.i, self.j] = -self.w
        x[self.j, self.i] = -self.w
        return x

    def solve(self, d, method="reduced"):
        b = self.divergence(d)
        if self.n == 1:
            return np.zeros(1)
        if method == "direct":
            return np.linalg.solve(self.matrix() + 1.0 / self.n, b)
        if method == "average":
            v = b / self.degree
            return v - v.mean()
        if method == "step":
            return b / (2.0 * self.degree.max())
        if method == "reduced":
            return self.invert(b)
        if method == "uniform" and np.all(self.w == 1):
            v = b / self.n
            other = np.ones(self.n, bool)
            other[self.anchors] = False
            v[other] = (b[other] + v[self.anchors].sum()) / len(self.anchors)
            return v
        raise ValueError("Unknown algorithm or nonuniform weights")

    def invert(self, b):
        """Apply the pseudoinverse to one or many inputs using a grounded anchor."""
        x = np.asarray(b, float)
        if x.ndim not in (1, 2) or x.shape[0] != self.n or not np.isfinite(x).all():
            raise ValueError("Expected loads on vertices")
        x = x - x.mean(axis=0)
        if self.n == 1:
            return x
        column = x.ndim == 1
        if column:
            x = x[:, None]
        # The leaves form an independent set. Store only the free anchor
        # columns of the grounded Laplacian. This is linear space for fixed k.
        free = self.anchors[1:]
        mask = np.ones(self.n, bool)
        mask[self.anchors] = False
        leaves = np.flatnonzero(mask)
        k = len(free)
        degree = self.degree
        y = np.zeros_like(x)
        if k:
            address = np.full(self.n, k, dtype=int)
            address[free] = np.arange(k)
            cols = np.zeros((self.n, k + 1))
            cols[self.j, address[self.i]] = -self.w
            cols[self.i, address[self.j]] = -self.w
            cols[free, np.arange(k)] = degree[free]
            connection = cols[leaves, :k]
            trans = connection.T / degree[leaves]
            schur = cols[free, :k] - trans @ connection
            y[free] = np.linalg.solve(schur, x[free] - trans @ x[leaves])
            y[leaves] = x[leaves] - connection @ y[free]
        else:
            y[leaves] = x[leaves]
        y[leaves] /= degree[leaves, None]
        y -= y.mean(0)
        return y[:, 0] if column else y

    def influence(self):
        """Coefficient matrix for every observed change and every output score."""
        if np.all(self.w == 1.0):
            # For a zero-mean load b, anchors v_i=b_i/n. For a leaf the
            # score is (b_i+sum_a v_a)/k. Only the two endpoints have load.
            x = np.zeros((self.n, self.m))
            col = np.arange(self.m)
            x[self.i, col] = -1.0
            x[self.j, col] = 1.0
            x[self.anchors] /= self.n
            leaves = np.ones(self.n, bool)
            leaves[self.anchors] = False
            x[leaves] = (x[leaves] + x[self.anchors].sum(0)) / len(self.anchors)
            return x
        pseudo = self.invert(np.eye(self.n))
        return (pseudo[:, self.j] - pseudo[:, self.i]) * self.w

    def trajectory(self, d, t):
        """Reference exponential solution from zero, for diagnostics only."""
        if not np.isfinite(t) or t < 0:
            raise ValueError("Negative or nonfinite time")
        x = self.solve(d, "direct")
        eig, q = np.linalg.eigh(self.matrix())
        return q @ (-np.expm1(-t * np.maximum(0.0, eig)) * (q.T @ x))

    def energy(self, d, x):
        residual = self.changes(x) - d
        return float(self.w @ np.square(residual))


def choose_anchors(x, priority, k):
    """First highest predicted score, then greedily cover Jaccard distances."""
    if type(k) is not int or k < 1 or x.ndim != 2 or x.dtype != bool or not len(x):
        raise ValueError("Expected indicators and a positive anchor count")
    q = np.asarray(priority, float)
    if q.shape != (len(x),) or not np.isfinite(q).all():
        raise ValueError("Invalid priority")
    k = min(k, len(x))
    totals = x.sum(1)
    result = [int(q.argmax())]
    worst = np.ones(len(x))
    # Rank is only a soft preference after the first anchor.
    rank = np.argsort(np.argsort(-q, kind="stable"), kind="stable")
    while len(result) < k:
        i = result[-1]
        common = x[:, x[i]].sum(1)
        denom = totals + totals[i] - common
        distance = (denom - common) / np.maximum(denom, 1)
        worst = np.minimum(worst, distance)
        worst[result] = -np.inf
        result.append(int((worst - 0.18 * rank / len(x)).argmax()))
    return np.array(result)


def worst_advantage(paths, base, influence, uncertainty, leader=None):
    """Tight uniform challenge over all compatible paths and a box of unknown edits.

    The base estimate includes all observed corrections. This routine makes
    no independence assumption about stochastic outcomes. The uncertainty
    set itself is a deterministic Cartesian product.
    """
    if leader is None:
        leader = paths.best(base)
    if not (paths.left[leader[0], leader[1]] and paths.right[leader[1], leader[2]]):
        raise ValueError("Incompatible leader")
    terms = []
    for value, coeff, rad, k in zip(base, influence, uncertainty, leader, strict=True):
        v = np.asarray(value, float)
        r = np.asarray(rad, float)
        h = np.asarray(coeff, float)
        if (
            h.shape != (len(v), len(r))
            or v.ndim != 1
            or r.ndim != 1
            or not np.isfinite(h).all()
            or not np.isfinite(r).all()
            or np.any(r < 0)
        ):
            raise ValueError("Check influence and radius")
        terms.append(v - v[k] + np.abs(h - h[k]) @ r)
    challenger = paths.best(terms)
    gap = paths.value(terms, challenger)
    return gap, challenger, terms


def best_other(paths, terms, leader):
    """Exclude exactly one three-level path. An empty set has value -infinity."""
    best = -np.inf
    chosen = None
    for j in range(3):
        data = [np.asarray(z, float).copy() for z in terms]
        low = -1.0 - 3.0 * sum(float(np.max(np.abs(v))) for v in data)
        data[j][leader[j]] = low
        p = paths.best(data)
        if p[j] != leader[j]:
            gap = paths.value(terms, p)
            if gap > best:
                chosen = p
                best = gap
    return best, chosen
