"""A finite attention response and its derivative when query strength changes."""

import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve


@dataclass(frozen=True)
class Memory:
    k: np.ndarray
    b: np.ndarray
    v: np.ndarray

    def __post_init__(self):
        if (
            self.k.ndim != 2
            or not self.k.shape[0]
            or not self.k.shape[1]
            or self.b.shape != (len(self.k),)
            or self.v.ndim != 2
            or len(self.v) != len(self.k)
            or not self.v.shape[1]
            or any(not np.isfinite(x).all() for x in (self.k, self.v, self.b))
        ):
            raise ValueError("Invalid attention coefficients")

    def cast(self, dtype="f"):
        return Memory(*(np.ascontiguousarray(x, dtype) for x in (self.k, self.b, self.v)))

    @property
    def size(self):
        return self.k.nbytes + self.b.nbytes + self.v.nbytes


@dataclass(frozen=True)
class Signal:
    y: np.ndarray
    z: np.ndarray
    d: np.ndarray
    slope: np.ndarray

    def as_tuple(self):
        return self.y, self.z, self.d, self.slope

    @property
    def energy(self):
        return float(np.sum(self.y.astype(float) ** 2))

    def loss(self, target):
        return float(
            np.sum((self.y - target.y) ** 2) / max(target.energy, 1e-30)
            + 0.05 * np.mean((self.z - target.z) ** 2)
        )


def mass_features(q, memory):
    """Return max-stabilized exponential features, without discarding the normalizer."""
    if q.ndim != 2 or q.shape[1] != memory.k.shape[1] or not len(q) or not np.isfinite(q).all():
        raise ValueError("Invalid queries")
    strength = np.asarray(q, dtype=float) @ memory.k.astype(float, copy=False).T
    strength *= 1 / math.sqrt(q.shape[1])
    score = strength + memory.b
    high = score.max(axis=1)
    score -= high[:, None]
    np.exp(score, out=score)
    total = score.sum(axis=1)
    z = high + np.log(total)
    return strength, score, total, z


def features(q, memory):
    dot, p, total, z = mass_features(q, memory)
    p /= total[:, None]
    slope = np.einsum("ij,ij->i", p, dot)
    dot -= slope[:, None]
    dot *= p
    return p, dot, z, slope


def response(q, memory, block=256):
    if not len(q) or type(block) is not int or block < 1:
        raise ValueError("Empty query or invalid block")
    y = np.empty((len(q), memory.v.shape[1]))
    z = np.empty(len(q))
    d = np.empty_like(y)
    slope = np.empty_like(z)
    v = memory.v.astype(float, copy=False)
    for i in range(0, len(q), block):
        part = slice(i, i + block)
        p, w, z[part], slope[part] = features(q[part], memory)
        y[part] = p @ v
        d[part] = w @ v
    out = Signal(y, z, d, slope)
    if not all(np.isfinite(v).all() for v in out.as_tuple()):
        raise ArithmeticError("Unrepresentable response or derivative")
    return out


def cells(k, m):
    """Balanced median split along the leading empirical principal direction."""
    if not 1 <= m <= len(k) or m & (m - 1):
        raise ValueError("The number of groups must be a power of two within the book")
    current = [np.arange(len(k))]
    while len(current) < m:
        new = []
        for ix in current:
            a = k[ix]
            centered = a - a.mean(axis=0)
            vec = np.linalg.eigh(centered.T @ centered)[1][:, -1]
            vec = vec * np.sign(vec[np.argmax(abs(vec))])
            order = ix[np.argsort(centered @ vec, kind="stable")]
            new.extend((order[: len(order) // 2], order[len(order) // 2 :]))
        current = new
    return current


def average(source, m):
    if not np.all(source.b == 0):
        raise ValueError("The source entries must have unit multiplicity")
    parts = cells(source.k, m)
    k = np.stack([source.k[idx].mean(axis=0, dtype=np.float64) for idx in parts])
    v = np.stack([source.v[idx].mean(axis=0, dtype=np.float64) for idx in parts])
    return Memory(k, np.log([len(r) for r in parts]), v)


def zero(m):
    """Population size, means, key covariance and key-value covariance at zero query."""
    p = m.b.astype(float)
    high = p.max()
    p = np.exp(p - high)
    total = high + np.log(p.sum())
    p /= p.sum()
    k = m.k.astype(float, copy=False)
    v = m.v.astype(float, copy=False)
    mu = p @ k
    nu = p @ v
    d = k - mu
    return total, mu, nu, d.T @ (p[:, None] * d), d.T @ (p[:, None] * (v - nu))


def power(c, exponent):
    a, b = np.linalg.eigh(c)
    if a.min() <= a.max() * 1e-12:
        raise ValueError("The key cloud does not span the query space")
    return (b * a**exponent) @ b.T


def match(source, initial):
    """Preserve the complete gradient and Hessian of the log mass at the origin."""
    z, u, _, c, _ = zero(source)
    z0, m, _, b, _ = zero(initial)
    transform = power(b, -0.5) @ power(c, 0.5)
    keys = (initial.k - m) @ transform + u
    return Memory(keys, initial.b.astype(float) + (z - z0), initial.v)


def constraints(source, initial):
    """AV=H is exactly the required response and first derivative at zero."""
    _, _, mean, _, cov = zero(source)
    z, mu, _, _, _ = zero(initial)
    p = np.exp(initial.b.astype(float) - z)
    a = np.vstack((p, (initial.k - mu).T * p))
    h = np.vstack((mean, cov))
    return a, h


class Regression:
    def __init__(self, q, memory, target):
        self.memory = memory
        p, w, _, _ = features(q, memory)
        self.a = p.T @ p
        self.b = w.T @ w
        self.f = p.T @ target.y
        self.g = w.T @ target.d

    def fit(self, penalty, tangent=0, equality=None):
        if penalty <= 0 or tangent < 0:
            raise ValueError("Require positive ridge and nonnegative derivative weight")
        gram = self.a + tangent * self.b
        rate = penalty * np.trace(gram) / len(gram)
        gram.flat[:: len(gram) + 1] += rate
        op = cho_factor(gram, check_finite=False)
        prior = self.memory.v.astype(float, copy=False)
        values = cho_solve(op, self.f + tangent * self.g + rate * prior, check_finite=False)
        if equality is not None:
            c, rhs = equality
            gain = cho_solve(op, c.T, check_finite=False)
            weight = np.linalg.solve(c @ gain, rhs - c @ values)
            values = values + gain @ weight
            if not np.allclose(c @ values, rhs, rtol=2e-8, atol=2e-8):
                raise ArithmeticError("Unstable equality constraint")
        return Memory(self.memory.k, self.memory.b, values)
