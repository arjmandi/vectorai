"""Independent reference for a nested mass-weighted question field."""

import numpy as np

from .rowan import check

SCALES = (4, 16, 64, 0)
MODES = ("solve", "step", "direct")


def partitions(m, scales=SCALES):
    m = np.asarray(m, float)
    n = len(m)
    check(n > 0 and m.shape == (n,) and np.all(m > 0) and np.isfinite(m).all())
    old = 1
    pos = np.arange(n)
    out = [np.eye(n)]
    for s in scales:
        check(isinstance(s, int) and s >= 0 and old > 0 and s % old == 0)
        cell = pos // (s or n)
        val = (cell[:, None] == cell[None, :]) * m[None, :]
        out.append(val / val.sum(1, keepdims=True))
        old = s
    return np.array(out)


def rates(strength):
    x = np.asarray(strength, float)
    check(x.ndim == 1 and len(x) > 0 and (x >= 0).all() and np.isfinite(x).all())
    return np.cumsum(x[::-1])[::-1]


def gains(strength, mode="solve", time=None):
    s = rates(strength)
    if mode == "step":
        check(time is None)
        return 1 - s / (1 + s[0])
    check(mode == "solve")
    h = 1 / (1 + s)
    if time is not None:
        check(time >= 0)
        return h + (1 - h) * np.exp(-(1 + s) * time)
    return h


def combine(y, h):
    y, h = np.asarray(y, float), np.asarray(h, float)
    check(y.ndim >= 2 and h.shape == (len(y) - 1,))
    return y[-1] + np.tensordot(h, y[:-1] - y[1:], axes=1)


def evolution(u, m, strength, mode="solve", time=None):
    return combine(partitions(m) @ u, gains(strength, mode, time))


def dense(u, m, strength, time=None):
    """Solve the positive linear system or the symmetric ODE in mass coordinates."""
    p = partitions(m)
    n = len(m)
    a = np.eye(n) + np.tensordot(strength, p[0] - p[1:], axes=1)
    target = np.linalg.solve(a, u)
    if time is None:
        return target
    root = np.sqrt(m)
    eigen, basis = np.linalg.eigh(a * root[:, None] / root[None, :])
    weights = (basis * np.exp(-time * eigen)) @ basis.T
    z = target + (weights * root[None, :] / root[:, None]) @ (u - target)
    return z


def energies(u, m, strength, z):
    p = partitions(m)
    change = z - p[1:] @ z
    cost = np.sum(np.asarray(m)[:, None] * (z - u) ** 2)
    return 0.5 * (cost + np.einsum("aji,aji,j,a->", change, change, m, strength))
