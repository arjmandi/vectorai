"""A sharp example for two different notions of replacing an attention bank."""

from math import isfinite, log1p, sqrt, tanh

import numpy as np


def bounds(n, m, p):
    if (
        type(n) is not int
        or type(m) is not int
        or not 1 <= m <= n
        or n < 2
        or not 0 < p < 1
        or (n % 2 and m % 2 != 1)
    ):
        raise ValueError("Check probe and retained counts")
    share = 0.0 if n == m else tanh(0.125 * log1p((p / (1 - p)) * (n / m)))
    return share, p * sqrt((n - m) / n)


def basis(n, rank):
    """Trigonometric directions with exactly equal leverage at every probe, in real arithmetic."""
    if rank < 0 or rank >= n or n < 1 or (rank % 2 and n % 2):
        raise ValueError("Use the appropriate parity")
    rows = np.arange(n)[:, None]
    phase = (2 * np.pi / n) * rows * np.arange(1, rank // 2 + 1)[None, :]
    u = sqrt(2 / n) * np.column_stack([np.cos(phase), np.sin(phase)])
    if rank % 2:
        u = np.column_stack([u, ((1 - 2 * (rows % 2)) / sqrt(n))])
    return u


def explicit(n, m, p):
    bounds(n, m, p)
    if n > 2048:
        raise ValueError("Use formulas for large fields")
    full = np.full((n, n), (1 - p) / n) + p * np.eye(n)
    u, v = basis(n, m - 1), basis(m, m - 1)
    # Choose the smallest scale of this simplex retaining at least half the uniform weight.
    z = p * (u @ v.T)
    beta = 1.0 if m == 1 else 2 * m * (-z.min())
    a = 1 / m + z / beta
    if not isfinite(beta) or not np.all(a > 0):
        raise ArithmeticError("Simplex failed to contain projections")
    values = np.full((m, n), 1 / n) + beta * (v @ u.T)
    return sqrt(n) * np.eye(n), np.log(full).T, np.eye(n), np.log(a).T, values


def evaluate(queries, key, value):
    logits = queries @ key.T / sqrt(key.shape[1])
    weight = np.exp(logits)
    mass = weight.sum(1)
    return mass, (weight / mass[:, None]) @ value
