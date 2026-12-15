"""Learn an affine response in the directions that change comparisons inside books."""

from dataclasses import dataclass

import numpy as np


def data(x):
    v = np.asarray(x, "d")
    if v.ndim != 2 or not v.size or not np.isfinite(v).all():
        raise ValueError("Check input vector collection")
    return v


def unit(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-14)


def scatter(books):
    total = None
    for z in books:
        v = data(z)
        c = v - v.mean(0)
        s = c.T @ c
        total = s if total is None else total + s
    if total is None or total.trace() <= 0:
        raise ValueError("Need within-book variation")
    return total * (len(total) / total.trace())


def eigen(s):
    if s.ndim != 2 or s.shape[0] != s.shape[1] or not np.allclose(s, s.T, atol=1e-9, rtol=0):
        raise ValueError("Expected a symmetric matrix")
    v, q = np.linalg.eigh(s)
    if v.min() < -1e-10 * max(1, v.max()):
        raise ValueError("Expected positive semidefinite matrix")
    return np.maximum(v, 0), q


@dataclass
class Affine:
    w: np.ndarray
    b: np.ndarray

    def apply(self, x):
        if x.ndim != 2 or x.shape[1] != self.w.shape[0] or not np.isfinite(x).all():
            raise ValueError("Check prediction request")
        # No order-of-addition change from another query being bought or skipped.
        v = np.einsum(
            "ni,ij->nj", x.astype("f"), self.w.astype("f", copy=False), optimize=False
        ) + self.b.astype("f", copy=False)
        return unit(v).astype("f")

    def compact(self):
        return Affine(np.ascontiguousarray(self.w, "f"), np.ascontiguousarray(self.b, "f"))


@dataclass
class Dynamics:
    mu: np.ndarray
    nu: np.ndarray
    initial: np.ndarray
    s: np.ndarray
    u: np.ndarray
    r: np.ndarray
    v: np.ndarray
    drive: np.ndarray

    @classmethod
    def fit(cls, x, y, shape, identity=False):
        a, b = data(x), data(y)
        if (
            len(a) != len(b)
            or (identity and a.shape[1] != b.shape[1])
            or shape.shape != (b.shape[1], b.shape[1])
        ):
            raise ValueError("Mismatched paired vectors")
        mu, nu = a.mean(0), b.mean(0)
        c = a - mu
        initial = np.eye(a.shape[1], b.shape[1]) * float(identity)
        d = b - nu - c @ initial
        s, u = eigen(c.T @ c)
        r, v = eigen(data(shape))
        return cls(mu, nu, initial, s, u, r, v, u.T @ (c.T @ d) @ v)

    def coefficients(self, time, penalty, emphasis):
        if not (0 <= emphasis <= 1 and penalty >= 0 and np.isfinite(penalty) and time >= 0):
            raise ValueError("Invalid response controls")
        rate = 1 + emphasis * (self.r - 1)
        slope = self.s[:, None] * rate[None, :] + penalty
        drive = self.drive * rate[None, :]
        if np.isposinf(time):
            if np.any(slope <= 0):
                raise ValueError("Use a positive penalty for the equilibrium of a singular flow")
            return drive / slope
        z = np.divide(
            -np.expm1(-time * slope), slope, out=np.full_like(slope, time), where=slope > 0
        )
        return z * drive

    def answer(self, time, penalty, emphasis):
        c = self.coefficients(time, penalty, emphasis)
        w = self.initial + self.u @ c @ self.v.T
        return Affine(w, self.nu - self.mu @ w)


def compare(x, y, shape):
    a, b = data(x), data(y)
    if a.shape != b.shape:
        raise ValueError("Incompatible response vectors")
    e = a - b
    return dict(
        cosine=float(np.mean(np.sum(unit(a) * unit(b), axis=1))),
        square=float(np.mean(np.sum(e * e, axis=1))),
        weighted=float(np.mean(np.sum((e @ shape) * e, axis=1))),
    )
