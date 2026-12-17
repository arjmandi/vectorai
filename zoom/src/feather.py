"""Positive path energies, two independent solvers and exact coarse-to-fine recovery."""

from dataclasses import dataclass

import numpy as np

from .beacon import require
from .native import extension


def solve(m, c, u, weighted=True):
    require(
        m.dtype == c.dtype == u.dtype
        and m.dtype in (np.float32, np.float64)
        and type(weighted) is bool,
        "Incompatible path precision",
    )
    mod = extension("feather")
    op = mod.f32 if m.dtype == np.float32 else mod.f64
    return op(*(np.ascontiguousarray(x) for x in (m, c, u)), weighted)


def residual(m, c, u, z):
    a = m[..., None] * (z - u)
    flow = c[:, :-1, :, None] * (z[:, :-1] - z[:, 1:])
    a[:, :-1] += flow
    a[:, 1:] -= flow
    return a


def dense(m, c, u):
    n = u.shape[1]
    require(n <= 512, "Small dense reference only")
    v = np.diff(np.eye(n), axis=0)
    mat = np.moveaxis(m, 1, 2)[..., None] * np.eye(n)
    mat += v.T @ (np.moveaxis(c[:, :-1], 1, 2)[..., None] * v)
    rhs = np.moveaxis(m[..., None] * u, 1, 2)
    return np.moveaxis(np.linalg.solve(mat, rhs), 1, 2)


@dataclass
class Layer:
    center: np.ndarray
    left: np.ndarray
    right: np.ndarray

    def recover(self, z):
        n = self.center.shape[1]
        require(
            z.shape[1] in (n, n + 1) and z[:, :n].shape == self.center.shape, "Wrong coarse values"
        )
        y = np.empty((len(z), n + z.shape[1], *z.shape[2:]), dtype=z.dtype)
        y[:, ::2] = z
        a = self.center + self.left[..., None] * z[:, :n]
        a[:, : z.shape[1] - 1] += self.right[:, : z.shape[1] - 1, :, None] * z[:, 1:]
        y[:, 1::2] = a
        return y

    @property
    def nbytes(self):
        return sum(t.nbytes for t in (self.center, self.left, self.right))


def reduce(m, c, u):
    """Eliminate all odd sites. The remaining graph is again a path."""
    n = m.shape[1]
    require(
        n >= 2
        and u.shape[:3] == m.shape == c.shape
        and (m > 0).all()
        and (c >= 0).all()
        and not c[:, -1].any(),
        "Expected a positive path",
    )
    keep = (n + 1) // 2
    deleted = n // 2
    left = c[:, :-1:2]
    right = c[:, 1::2]
    middle = m[:, 1::2]
    total = left + right + middle
    a, r, s = left / total, right / total, middle / total
    correction = s[..., None] * u[:, 1::2]
    layer = Layer(correction, a, r)
    mass = m[:, ::2].copy()
    load = mass[..., None] * u[:, ::2]
    mass[:, :deleted] += left * s
    mass[:, 1:] += right[:, : keep - 1] * s[:, : keep - 1]
    load[:, :deleted] += left[..., None] * correction
    load[:, 1:] += right[:, : keep - 1, :, None] * correction[:, : keep - 1]
    edges = np.zeros_like(mass)
    edges[:, : keep - 1] = left[:, : keep - 1] * r[:, : keep - 1]
    return (mass, edges, load / mass[..., None]), layer


def pyramid(m, c, u, limit=1):
    require(type(limit) is int and limit > 0, "Invalid coarse width")
    stack = []
    while m.shape[1] > limit:
        (m, c, u), layer = reduce(m, c, u)
        stack.append(layer)
    return (m, c, u), stack


def reconstruct(problem, stack):
    out = solve(*problem)
    for layer in reversed(stack):
        out = layer.recover(out)
    return out
