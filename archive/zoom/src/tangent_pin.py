"""Positive weights for exact finite observations and a separate relative-mass pursuit."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky, null_space, qr, solve_triangular, svd
from scipy.optimize import linprog, nnls

from .tangent import Memory, features
from .tangent_remove import best, design


def residual(a, b):
    return float(np.max(np.abs(a - b)) / max(1.0, np.max(np.abs(b))))


@dataclass(frozen=True)
class Pins:
    exact: Memory
    prior: Memory
    indices: np.ndarray
    mat: np.ndarray
    rhs: np.ndarray
    solver: str
    condition: float
    mass_error: float
    value_error: float

    def null(self):
        return null_space(self.mat, rcond=1e-12)


def orthogonal(f):
    """Orthonormalize the row space, including repeated or zero derivative rows."""
    q, r, _ = qr(f.T, mode="economic", pivoting=True)
    s = np.count_nonzero(np.abs(r.diagonal()) > np.abs(r[0, 0]) * 1e-12)
    if s == 0:
        raise ArithmeticError("Empty moment space")
    return q[:, :s].T


def sparse_mass(f):
    rank, n = f.shape
    basis = qr(f, pivoting=True, mode="r")[1][:rank]
    weight = np.zeros(n)
    weight[basis] = 0.5
    target = f.sum(axis=1) - 0.5 * f[:, basis].sum(axis=1)
    method = "nnls"
    try:
        extra, _ = nnls(f, target, maxiter=8 * rank)
    except RuntimeError:
        extra = np.zeros_like(weight)
    if np.count_nonzero(extra) > rank or residual(f @ extra, target) > 1e-9:
        result = linprog(
            np.zeros(n),
            A_eq=f,
            b_eq=target,
            method="highs-ds",
            options={"primal_feasibility_tolerance": 1.0e-9, "dual_feasibility_tolerance": 1.0e-9},
        )
        if not result.success:
            raise ArithmeticError("No feasible numerical cubature")
        extra = np.maximum(result.x, 0)
        method = "simplex"
    weight += extra
    idx = np.flatnonzero(weight > 0)
    if len(idx) > 2 * rank or residual(f[:, idx] @ weight[idx], f.sum(axis=1)) > 1.0e-7:
        raise ArithmeticError("Mass support or accuracy failure")
    return idx, weight[idx], method


def pin(q, source):
    if np.any(source.b != 0):
        raise ValueError("This construction starts with equal weights")
    p, w, _, _ = features(q, source)
    f = orthogonal(np.vstack((p, w)))
    idx, weight, method = sparse_mass(f)
    a = f[:, idx] * weight
    b = f @ source.v
    near = source.v[idx].astype(float)
    u, s, vt = svd(a, full_matrices=False)
    if s[-1] <= s[0] * 1.0e-12:
        raise ArithmeticError("Rank lost in value recovery")
    value = near + (vt.T / s) @ (u.T @ (b - a @ near))
    mem = Memory(source.k[idx], np.log(weight), value)
    prior = Memory(mem.k, mem.b, near)
    return Pins(
        mem,
        prior,
        idx,
        a,
        b,
        method,
        float(s[0] / s[-1]),
        residual(a.sum(axis=1), f.sum(axis=1)),
        residual(a @ value, b),
    )


class Constrained:
    def __init__(self, pins, q, target):
        self.pins = pins
        basis = pins.null()
        self.basis = basis
        if basis.shape[1] + len(pins.mat) != len(pins.indices):
            raise ArithmeticError("Unstable null space")
        p, _, _, _ = features(q, pins.exact)
        x = p @ basis
        self.g = x.T @ x
        self.rhs = x.T @ (target.y - p @ pins.exact.v)
        self.ridge_scale = np.sum(p * p) / p.shape[1]

    def fit(self, penalty):
        if penalty <= 0:
            raise ValueError("Positive ridge required")
        g = self.g.copy()
        if len(g):
            g.flat[:: len(g) + 1] += penalty * self.ridge_scale
            val = self.pins.exact.v + self.basis @ np.linalg.solve(g, self.rhs)
        else:
            val = self.pins.exact.v
        err = residual(self.pins.mat @ val, self.pins.rhs)
        if err > 1e-7:
            return self.pins.exact, True
        return Memory(self.pins.exact.k, self.pins.exact.b, val), False


def positive(x, penalty=0.001):
    """Fit x @ a close to one with ridge toward equal weights and a strict floor."""
    n = x.shape[1]
    if n < 1 or penalty <= 0 or np.any(x < 0) or not np.any(x):
        raise ValueError("Invalid features or ridge")
    gram = x.T @ x
    ridge = penalty * gram.trace() / n
    gram.flat[:: n + 1] += ridge
    rhs = x.sum(axis=0) + ridge / n
    r = cholesky(gram, lower=False)
    goal = solve_triangular(r.T, rhs, lower=True)
    lower = np.full(n, 0.001 / n)
    w, _ = nnls(r, goal - r @ lower, maxiter=n * 8)
    return w + lower


def normalized(data, source, targets, step=8):
    n = len(source.k)
    if (
        not targets
        or tuple(sorted(set(targets))) != targets
        or targets[0] < 1
        or targets[-1] > n
        or step < 1
        or data.columns.shape[1] != n
    ):
        raise ValueError("Invalid support")
    out = {}
    chosen = np.empty(0, np.int64)
    r = np.ones(len(data.s))
    for t in targets:
        while len(chosen) < t:
            z = np.asarray(r / data.s, dtype="f") @ data.columns
            score = z / np.maximum(data.rms, 1e-30)
            score[chosen] = -np.inf
            add = best(score, min(step, t - len(chosen)))
            chosen = np.r_[chosen, add]
            x = n * design(data, chosen)
            a = positive(x)
            r = 1.0 - x @ a
        weight = a * (n / a.sum())
        out[t] = Memory(source.k[chosen], np.log(weight), np.zeros_like(source.v[chosen]))
    return out
