"""Survival of a response under rival purchases. No training or assessment data."""

from dataclasses import dataclass

import numpy as np


def require(test, reason):
    if not test:
        raise ValueError(reason)


def probability(x):
    y = np.asarray(x, float)
    require(
        y.size > 0 and np.isfinite(y).all() and y.min() >= 0 and y.max() <= 1,
        "Expected probabilities",
    )
    return y


def divided_union(t, r):
    """Polynomial form of (1-product(1-t*r))/t, including the t=0 limit."""
    y = np.zeros_like(t, dtype=float)
    for k in range(r.shape[-1]):
        p = r[..., k]
        y = p + (1 - t * p) * y
    return y


def projected(p, union):
    a = probability(p)
    b = probability(union)
    require(a.ndim >= 1 and b.shape == a.shape[:-1], "Shape mismatch")
    return np.minimum(np.maximum(b, a.max(axis=-1)), np.minimum(1, a.sum(axis=-1)))


def root(r, depth=48):
    """Find the positive normalizer. Categorical and deterministic rows use exact endpoints."""
    q = probability(r)
    require(q.ndim >= 1 and type(depth) is int and 0 <= depth <= 60, "Invalid bisection")
    total = q.sum(axis=-1)
    require(np.all((total == 0) | (total >= 1 - 1e-12)), "Missing conditional mass")
    lo = np.zeros_like(total)
    hi = np.ones_like(total)
    for _ in range(depth):
        mid = (lo + hi) * 0.5
        left = divided_union(mid, q) > 1
        lo = np.where(left, mid, lo)
        hi = np.where(left, hi, mid)
    # A vanishingly rare second event may coexist with a certain one.
    return np.where(q.max(axis=-1) == 1, 1.0, np.where(total <= 1 + 2e-15, 0.0, 0.5 * (lo + hi)))


def scans(x):
    unit = np.ones((*x.shape[:-1], 1))
    first = np.cumprod(np.concatenate((unit, x[..., :-1]), axis=-1), axis=-1)
    last = np.cumprod(np.concatenate((unit, x[..., 1:][..., ::-1]), axis=-1), axis=-1)[..., ::-1]
    return first * last


@dataclass(frozen=True)
class Law:
    p: np.ndarray
    union: np.ndarray
    t: np.ndarray
    r: np.ndarray

    @classmethod
    def from_probabilities(cls, p, union, depth=48):
        a = probability(p)
        b = projected(a, union)
        r = np.divide(a, b[..., None], out=np.zeros_like(a), where=b[..., None] > 0)
        return cls(a, b, root(r, depth), r)

    def cut(self, key):
        return Law(self.p[key], self.union[key], self.t[key], self.r[key])

    def value(self, x):
        return 1 - self.union * divided_union(self.t, self.r * probability(x))

    def derivative(self, x):
        return -self.p * scans(1 - self.t[..., None] * self.r * probability(x))

    def table(self, kind="entropy"):
        """All binary choices on the last dimension, little-endian bit order."""
        d = self.p.shape[-1]
        require(
            0 < d <= 16 and kind in ("entropy", "independent", "common", "sum", "none"),
            "Invalid table",
        )
        v = np.zeros((*self.union.shape, 1 << d))
        if kind == "none":
            return v + 1
        if kind == "independent":
            v[..., 0] = 1
        for j in range(d):
            count = 1 << j
            prev = v[..., :count]
            out = v[..., count : 2 * count]
            a = self.p[..., j, None]
            if kind == "entropy":
                # Here v is the unconditional failure probability.
                out[:] = a + (1 - self.t[..., None] * self.r[..., j, None]) * prev
            elif kind == "common":
                np.maximum(a, prev, out=out)
            elif kind == "sum":
                np.minimum(1, a + prev, out=out)
            else:
                np.multiply(1 - a, prev, out=out)
        return v if kind == "independent" else 1 - v

    def residual(self):
        achieved = 1 - self.value(np.ones_like(self.p))
        return np.abs(achieved - self.union)


@dataclass(frozen=True)
class Potential:
    """One source-conditional term per possible correct source and one fallback."""

    base: np.ndarray
    value: np.ndarray
    rivals: Law

    def check(self):
        require(
            self.value.ndim == 2
            and self.value.shape[1] > 0
            and self.base.shape == self.value.shape[:-1]
            and np.isfinite(self.base).all()
            and np.isfinite(self.value).all(),
            "Invalid utility",
        )
        require(
            self.rivals.p.shape == (*self.value.shape, self.value.shape[1])
            and np.all(np.diagonal(self.rivals.p, axis1=-2, axis2=-1) == 0),
            "A source is its own rival",
        )
        return self

    def integral(self, x):
        q = probability(x)
        require(q.shape == self.value.shape, "Wrong positions")
        survival = self.rivals.value(q[:, None, :])
        return (q * self.value * survival).sum(1) + self.base * np.prod(1 - q, axis=1)

    def gradient(self, x):
        q = probability(x)
        require(q.shape == self.value.shape, "Wrong positions")
        direct = self.value * self.rivals.value(q[:, None, :])
        competition = np.einsum("ni,nij->nj", q * self.value, self.rivals.derivative(q[:, None, :]))
        return direct + competition - self.base[:, None] * scans(1 - q)
