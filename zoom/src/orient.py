"""Numerical records for continuous changes in an attention parameter. No text loader."""

from dataclasses import dataclass
from math import factorial

import numpy as np
from scipy.special import ive

from .portrait import ensure
from .voice_encoder import normalize

DIM = 384
TERMS = 24
RANK = 6
GUARD = 2.0e-11
MAX = 4.0
GRID = 33


def checked(t):
    x = np.asarray(t, dtype=float)
    ensure(x.ndim == 1 and len(x) > 0 and (x >= 0).all() and (x <= MAX).all())
    return x


def validate(z):
    x = np.asarray(z, dtype=float)
    ensure(
        x.ndim == 2
        and len(x) > 0
        and x.shape[1] == DIM
        and np.max(np.abs(np.linalg.norm(x, axis=1) - 1)) < 2e-10
    )
    return x


def angles(m):
    return np.pi * (np.arange(m) + 0.5) / m


def nodes(m):
    return 2 + 2 * np.cos(angles(m))


def weights(t, r, n):
    x = (checked(t) - 2) * r
    coef = ive(np.arange(n)[None, :], x[:, None])
    coef[:, 1:] *= 2
    tail = np.maximum(0.0, 1 - np.sum(abs(coef), axis=1)) + GUARD
    ensure(np.isfinite(coef).all())
    return coef, tail


def score(y, z, limit=None):
    n = np.linalg.norm(y, axis=1)
    estimate = np.einsum("ij,ij->i", y, z) / np.maximum(n, 1e-250)
    if limit is None:
        return estimate, np.full(len(n), -1.0), np.ones(len(n))
    radius = np.where(n > limit, 2 * limit / np.maximum(n, 1e-250) + GUARD, 2.0)
    return interval(estimate, radius)


def interval(center, radius):
    center = np.clip(center, -1.0, 1.0)
    return center, np.maximum(-1, center - radius), np.minimum(1, center + radius)


@dataclass
class Source:
    u: np.ndarray
    c: np.ndarray
    logit: np.ndarray

    def __post_init__(self):
        self.u = validate(self.u)
        self.c = np.asarray(self.c, float)
        self.logit = np.asarray(self.logit, float)
        ensure(
            self.c.shape == self.logit.shape == (len(self.u),)
            and (self.c > 0).all()
            and np.isfinite(self.c).all()
            and np.max(abs(self.logit)) <= 3.0
        )
        low, high = self.logit.min(), self.logit.max()
        self.r = float((high - low) / 2)
        self.y = (
            np.clip((self.logit - (high + low) / 2) / self.r, -1.0, 1.0)
            if self.r
            else self.logit * 0
        )
        self.alpha = self.c * np.exp(2 * self.logit)
        self.alpha /= self.alpha.sum()

    def full(self, t):
        """Raw formula provided for verification, independent of all centering."""
        s = checked(t)
        return normalize((self.c * np.exp(s[:, None] * self.logit)) @ self.u)

    def raw(self, t):
        x = (checked(t) - 2) * self.r
        return (self.alpha * np.exp(x[:, None] * self.y)) @ self.u

    def moments(self, d):
        v = np.polynomial.chebyshev.chebvander(self.y, d - 1)
        return (v.T * self.alpha) @ self.u

    def projector(self, d=TERMS, h=RANK):
        ensure(0 < h <= min(d, GRID))
        directions = self.full(np.linspace(0, MAX, GRID))
        basis = np.linalg.svd(directions, full_matrices=False)[2][:h].copy()
        m = self.moments(d)
        coeff = m @ basis.T
        residual = m - coeff @ basis
        return Packet(self.r, basis, coeff, residual @ residual.T)

    def interpolate(self, t, m, use_unit=False):
        a = self.full(nodes(m)) if use_unit else self.raw(nodes(m))
        return interpolate(a, t, None if use_unit else self.r)


@dataclass
class Packet:
    r: float
    basis: np.ndarray
    coeff: np.ndarray
    residual: np.ndarray
    complete: bool = True

    def verify(self):
        ensure(self.coeff.ndim == 2)
        d, h = self.coeff.shape
        ensure(
            0 <= self.r <= 3
            and 0 < h <= d
            and self.basis.shape == (h, DIM)
            and self.residual.shape == (d, d)
            and np.max(abs(self.basis @ self.basis.T - np.eye(h))) < 1e-10
            and np.isfinite(self.coeff).all()
            and np.max(abs(self.residual - self.residual.T)) < 1e-10
            and np.linalg.eigvalsh(self.residual).min() >= -1.0e-10
        )

    def export(self, full=True):
        self.verify()
        ensure(self.complete or not full)
        tri = np.triu_indices(len(self.coeff)) if full else np.diag_indices(len(self.coeff))
        return np.concatenate(
            [[self.r], self.basis.ravel(), self.coeff.ravel(), self.residual[tri]]
        ).astype("<f8")

    @classmethod
    def load(cls, values, d=TERMS, h=RANK, full=True):
        tri = np.triu_indices(d) if full else np.diag_indices(d)
        end = 1 + h * DIM
        last = end + h * d
        ensure(values.shape == (last + len(tri[0]),) and values.dtype == np.dtype("<f8"))
        g = np.zeros((d, d))
        g[tri] = values[last:]
        g.T[tri] = values[last:]
        obj = cls(
            float(values[0]), values[1:end].reshape(h, DIM), values[end:last].reshape(d, h), g, full
        )
        obj.verify()
        return obj

    def depths(self, t, z, full=True):
        """Audit all prefix depths. The separate active reader skips retired columns."""
        z = validate(z)
        beta, eta = weights(t, self.r, len(self.coeff))
        a = beta @ self.coeff
        coords = z @ self.basis.T
        return projected(self, beta, eta, a, coords, full)


def projected(packet, beta, eta, a, coords, full=True):
    ensure(packet.complete or not full)
    num = np.cumsum(coords * a, axis=1)
    rest = np.cumsum((a * a)[:, ::-1], axis=1)[:, ::-1]
    omitted = np.column_stack([rest[:, 1:], np.zeros(len(a))])
    if not full:
        errors = abs(beta) @ np.sqrt(np.maximum(0.0, np.diag(packet.residual)))
        norm = np.sqrt(np.maximum(np.cumsum(a * a, axis=1), 0.0))
        delta = np.sqrt(omitted + errors[:, None] ** 2) + eta[:, None]
        center = num / np.maximum(norm, 1e-250)
        radius = np.where(norm > delta, 2 * delta / np.maximum(norm, 1e-250) + GUARD, 2.0)
        return interval(center, radius)
    err = np.maximum(0.0, np.einsum("ij,ij->i", beta @ packet.residual, beta))
    length = np.sqrt(rest[:, :1] + err[:, None])
    left = np.sqrt(np.maximum(0.0, 1.0 - np.cumsum(coords * coords, axis=1)))
    limit = left * np.sqrt(omitted + err[:, None]) + 2 * eta[:, None]
    safe = np.maximum(length, 1e-250)
    return interval(num / safe, np.where(length > eta[:, None], limit / safe + GUARD, 2.0))


def interpolate(samples, t, r):
    m = len(samples)
    x = checked(t) / 2 - 1
    ensure(samples.shape == (m, DIM))
    mat = 2 * np.cos(np.arange(m)[:, None] * angles(m)) / m
    mat[0] *= 0.5
    basis = np.polynomial.chebyshev.chebvander(x, m)
    value = (basis[:, :m] @ mat) @ samples
    if r is None:
        return value, None
    limit = (
        abs(basis[:, m]) * ((2 * r) ** m * np.exp(2 * r) * 2.0 ** (1 - m) / factorial(m)) + GUARD
    )
    return value, limit


def ordered(coef, z, t, r):
    beta, eta = weights(t, r, len(coef))
    return score(beta @ coef, z, eta)


def stop(low, high):
    """For every request select the first certified depth or the full allowance."""
    ensure(low.ndim == 3 and low.shape == high.shape and (low <= high).all() and low.shape[1] >= 2)
    m, n, h = low.shape
    live = np.ones((m, n), bool)
    bill = np.zeros(m, int)
    depth = np.zeros(m, int)
    passed = np.zeros(m, bool)
    best = np.full((m, n), -1.0)
    worst = np.ones((m, n))
    for k in range(h):
        active = ~passed
        bill += live.sum(1) * active
        depth += active
        best = np.maximum(best, low[:, :, k])
        worst = np.minimum(worst, high[:, :, k])
        ensure((best <= worst + 1e-12).all())
        live[active] &= worst[active] >= best[active].max(1, keepdims=True)
        passed = live.sum(1) == 1
        ensure((live.sum(1) > 0).all())
    return live, bill, depth, passed
