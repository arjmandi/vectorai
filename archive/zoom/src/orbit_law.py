"""Reference geometry for rotary probes and reducing augmented logits by one dimension."""

import math
from dataclasses import dataclass

import numpy as np


def omega(width, base=5_000_000.0):
    if width <= 0 or width % 2 or not (math.isfinite(base) and base > 0):
        raise ValueError("Check rotary parameters")
    return base ** (-np.arange(0, width, 2, dtype=float) / width)


def rotate(q, position, base=5_000_000.0):
    q = np.asarray(q, dtype=float)
    a = omega(q.shape[-1], base) * np.asarray(position, dtype=float)[..., None]
    x, y = np.split(q, 2, axis=-1)
    return np.concatenate([np.cos(a) * x - np.sin(a) * y, np.sin(a) * x + np.cos(a) * y], axis=-1)


def rate(q, base=5_000_000.0):
    q = np.asarray(q, dtype=float)
    a = omega(q.shape[-1], base)
    x, y = np.split(q, 2, axis=-1)
    return np.concatenate([-a * y, a * x], axis=-1)


def augmented(t, scalar):
    return np.concatenate((t, np.broadcast_to(scalar, t.shape[:-1])[..., None]), -1)


def dot(a, b):
    return (a * b).sum(-1, keepdims=True)


def moment(x):
    return np.swapaxes(x, -2, -1) @ x / x.shape[-2]


def system(q, key, bias, step):
    """For independent uniform draws over probes and (possibly extended) keys."""
    q = np.asarray(q, dtype=float)
    k = np.asarray(key, dtype=float)
    bias = np.asarray(bias, dtype=float)
    if (
        q.ndim != 3
        or k.ndim != 3
        or q.shape[::2] != k.shape[::2]
        or bias.shape != k.shape[:2]
        or min(*q.shape, *k.shape) < 1
        or not math.isfinite(step)
        or step < 0
    ):
        raise ValueError("Expected grouped probes, keys and log weights")
    x = augmented(q, 1)
    dx = augmented(step * rate(q), 0)
    y = augmented(k / math.sqrt(k.shape[-1]), bias)
    return moment(x) + moment(dx), moment(y - y.mean(1, keepdims=True))


def reg(a, ridge):
    return ridge * np.maximum(a.diagonal(axis1=-2, axis2=-1).mean(-1), 1.0e-12)


def jitter(x, ridge):
    return x + np.eye(x.shape[-1]) * reg(x, ridge)[:, None, None]


def solve(m, x):
    return np.linalg.solve(m, x[..., None])[..., 0]


def form(m, u):
    return np.einsum("hi,hij,hj->h", u, m, u)


@dataclass(frozen=True)
class Drop:
    """The augmented rank-d logit map is I - a b^T."""

    a: np.ndarray
    b: np.ndarray

    def __post_init__(self):
        if (
            self.a.ndim != 2
            or self.a.shape != self.b.shape
            or min(self.a.shape) < 1
            or self.a.shape[-1] < 2
            or not np.allclose(dot(self.a, self.b), 1, atol=1e-8, rtol=0)
        ):
            raise ValueError("Expected two dual vectors per head")

    def cost(self, x, y):
        return form(x, self.a) * form(y, self.b)

    def project(self, fixed=False):
        a, b = self.a, self.b
        d = a.shape[1] - 1
        c = dot(a[:, :-1], b[:, :-1])
        keep = (np.abs(c) < 0.25) | fixed
        if np.any(keep & (a[:, -1:] == 0)):
            raise ValueError("This direction needs a key transform")
        # Either make the last coordinate of a equal to one, or balance ||v|| and sqrt(d)||u||.
        p = np.linalg.norm(a[:, :-1], axis=1, keepdims=True)
        q = np.linalg.norm(b[:, :-1], axis=1, keepdims=True)
        scale = np.copysign(np.sqrt(math.sqrt(d) * p / np.where(keep, 1.0, q)), a[:, -1:])
        g = np.where(keep, a[:, -1:], scale)
        a = a / g
        b = b * g
        denom = np.where(keep, 1.0, c)
        left = np.where(keep, -1.0, (b[:, -1:] - 1) / denom)
        right = np.where(keep, 0.0, (a[:, -1:] - 1) / denom)
        return Map(a[:, :-1], b[:, :-1], left, right)


@dataclass(frozen=True)
class Map:
    u: np.ndarray
    v: np.ndarray
    left: np.ndarray
    right: np.ndarray

    def queries(self, q):
        x = self.left[:, None] * dot(q, self.u[:, None]) - 1.0
        return q + self.v[:, None] * x

    def keys(self, k, bias=0.0):
        x = self.right[:, None] * dot(k, self.v[:, None])
        x = x - math.sqrt(k.shape[-1]) * np.asarray(bias)[..., None]
        return k + self.u[:, None] * x


def symmetric(a):
    return (a + a.swapaxes(-1, -2)) / 2


@dataclass(frozen=True)
class Family:
    x: np.ndarray
    y: np.ndarray
    mean: np.ndarray
    covariance: np.ndarray
    ridge: float

    @classmethod
    def from_moments(cls, a, b, ridge=0.01):
        x, y = [symmetric(np.asarray(t, dtype=float)) for t in (a, b)]
        if (
            x.ndim != 3
            or x.shape != y.shape
            or x.shape[1] != x.shape[2]
            or x.shape[1] < 2
            or not (math.isfinite(ridge) and ridge > 0)
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
            or not np.allclose(x[:, -1, -1], 1, atol=1e-6, rtol=0)
        ):
            raise ValueError("Invalid system of moments")
        mean = x[:, :-1, -1]
        cov = x[:, :-1, :-1] - mean[:, :, None] * mean[:, None, :]
        return cls(jitter(x, ridge), jitter(y, ridge), mean, cov, ridge)

    def ordinary(self, direction=None):
        """For h=0, use the covariance-constrained direction from arXiv:2610.36520."""
        if direction is None:
            v = solve(jitter(self.covariance, self.ridge), self.mean)
            norm = dot(v, self.mean)
            if np.any(norm <= 0):
                raise ValueError("A zero mean admits no mean-one fold")
            direction = v / norm
        a = augmented(-direction, 1)
        return Drop(a, augmented(np.zeros_like(direction), 1))

    def compensate(self, original):
        """Best second vector given the key-only fold direction."""
        a = original.a
        b = solve(self.y, a)
        return Drop(a, b / dot(a, b))

    def paired(self):
        """Rank-d optimum, returned with its objective value per head."""
        w = np.linalg.cholesky(self.y)
        wt = w.swapaxes(-1, -2)
        eig, vec = np.linalg.eigh(symmetric(wt @ self.x @ w))
        z = vec[:, :, 0]
        return Drop((w @ z[:, :, None])[:, :, 0], solve(wt, z)), eig[:, 0]

    def cost(self, d):
        return d.cost(self.x, self.y)
