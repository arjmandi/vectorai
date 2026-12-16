"""Two equations induced by reciprocal predictions on a sparse graph."""

from dataclasses import dataclass

import numpy as np

from .reciprocal_data import K, edges


def vector(x, n):
    v = np.asarray(x, dtype=np.float64)
    if v.shape != (n,) or not np.isfinite(v).all():
        raise ValueError("Check finite vector")
    return v


@dataclass
class State:
    start: np.ndarray
    load: np.ndarray
    weight: np.ndarray
    degree: np.ndarray
    upper: np.ndarray
    reverse: np.ndarray
    conserve: bool

    def apply(self, x, scale):
        """Apply the screened linear operator without allocating the full square matrix."""
        k = len(self.upper)
        y = (self.weight + scale * self.degree) * x
        y[:k] -= scale * (self.upper @ x)
        y[k:] -= scale * (self.reverse.T @ x[:k])
        return y

    def rhs(self, scale):
        return self.weight * self.start + scale * self.load

    def error(self, x, scale):
        r = self.rhs(scale) - self.apply(x, scale)
        if self.conserve:
            return float(np.sum(abs(r)))
        return float(np.max(abs(r) / self.weight))

    def solve(self, scale):
        if not 0 <= scale < np.inf:
            raise ValueError("Need a finite nonnegative strength")
        if scale == 0:
            return self.start.copy(), self.start.copy(), 0.0
        k = len(self.upper)
        d = self.weight + scale * self.degree
        b = self.rhs(scale)
        early = self.start + (b - self.apply(self.start, scale)) / d
        # The rows outside the landmarks have no interactions among themselves.
        right = scale * self.upper[:, k:]
        bottom = scale * self.reverse / d[k:]
        corner = np.diag(d[:k]) - scale * self.upper[:, :k] - right @ bottom.T
        v = b[k:] / d[k:]
        a = np.linalg.solve(corner, b[:k] + right @ v)
        x = np.concatenate((a, v + bottom.T @ a))
        residual = self.error(x, scale)
        if not np.isfinite(x).all() or not np.isfinite(early).all() or not np.isfinite(residual):
            raise ArithmeticError("Nonfinite solution")
        if self.conserve and (np.min(x) <= 0 or np.min(early) <= 0):
            raise ArithmeticError("Invalid transferred masses")
        return x, early, residual


class Graph:
    def __init__(self, base, directed, k=K):
        n = len(base)
        if k < 1 or n <= k:
            raise ValueError("Invalid graph size")
        p = vector(base, n)
        i, j = edges(n, k)
        x = vector(directed, 2 * len(i))
        if np.any(x <= 0) or np.any(p <= 0):
            raise ValueError("Positive predictions required")
        self.p = p
        a, b = np.split(x, 2)
        self.forward = np.zeros((k, n))
        self.backward = np.zeros((k, n))
        self.forward[i, j] = a
        self.backward[i, j] = b
        mask = j < k
        self.forward[j[mask], i[mask]] = b[mask]
        self.backward[j[mask], i[mask]] = a[mask]
        self.k = k

    def outward(self):
        return np.concatenate((self.forward.sum(1), self.backward[:, self.k :].sum(0)))

    def incoming(self):
        k = self.k
        return np.concatenate((self.backward @ self.p, self.forward[:, k:].T @ self.p[:k]))

    def flow(self):
        return State(
            start=self.p,
            load=np.zeros_like(self.p),
            weight=np.ones_like(self.p),
            degree=self.outward(),
            upper=self.backward,
            reverse=self.forward[:, self.k :],
            conserve=True,
        )

    def gradient(self, smooth=False):
        k = self.k
        a, b = self.forward, self.backward
        w = np.sqrt((self.p[:k, None] * a) * (self.p[None, :] * b))
        target = np.zeros_like(w)
        if not smooth:
            # Positive on (i,j) when j should have higher log relevance.
            ratio = np.divide(a, b, out=np.ones_like(a), where=b > 0)
            target = np.log(ratio) * w
        return State(
            start=np.log(self.p),
            load=np.concatenate((-target.sum(1), target[:, k:].sum(0))),
            weight=self.p,
            degree=np.concatenate((w.sum(1), w[:, k:].sum(0))),
            upper=w,
            reverse=w[:, k:],
            conserve=False,
        )
