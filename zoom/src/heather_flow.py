"""Reference dynamics between two question-conditioned attention distributions."""

from dataclasses import dataclass

import numpy as np

from .guten import check

MIX = 2.0**-20
K = 16
STAGES = (2, 4, K)
DIRECT = ("question", "fixed", "rise", "symmetric")
TERMS = (*DIRECT, "peak2", "peak4", "peak16", "area")
PROBES = ("question", "answer")
BANDS = 4
LAYERS = 36
HEADS = 32


def prepare(a):
    x = np.asarray(a, dtype="d")
    check(x.ndim >= 1 and x.shape[-1] >= 2 and np.isfinite(x).all() and (x >= 0).all())
    total = x.sum(axis=-1, keepdims=True)
    check(np.max(abs(total - 1)) < 5e-5)
    return (1 - MIX) * (x / total) + MIX / x.shape[-1]


def bridge(a, b, exposure):
    check(a.shape == b.shape and a.ndim == 1 and min(a.min(), b.min()) > 0)
    d = np.log(a) - np.log(b)
    v = np.log(b) + np.asarray(exposure, dtype="d")[..., None] * d
    y = np.exp(v - v.max(-1, keepdims=True))
    return y / y.sum(-1, keepdims=True)


def midpoint(a, b):
    v = np.sqrt(a * b)
    return v / v.sum(-1, keepdims=True)


def trajectory(a, b, k=K):
    check(k > 0 and (k & (k - 1)) == 0 and a.shape == b.shape)
    path = [b, a]
    while len(path) <= k:
        new = [path[0]]
        for x, y in zip(path[:-1], path[1:], strict=True):
            new.extend([midpoint(x, y), y])
        path = new
    return np.stack(path, axis=-2)


def statistics(a, b):
    """Unregularized SAGE endpoints, direct controls and head-specific interiors."""
    check(a.shape == b.shape)
    x, y = prepare(a), prepare(b)
    maximum = np.maximum(x, y)
    events = trajectory(x, y)
    delta = a.astype("d") - b.astype("d")
    result = [a, b, np.maximum(0, delta), (x - y) * (np.log(x) - np.log(y))]
    for size in STAGES:
        result.append(events[..., :: K // size, :].max(-2) - maximum)
    result.append(((x + y) / 2 + events[..., 1:-1, :].sum(-2)) / K)
    f = np.stack(result, -1)
    check(f.shape == (*a.shape, len(TERMS)))
    check((f >= 0).all() and (f[..., 4] <= f[..., 5]).all() and (f[..., 5] <= f[..., 6]).all())
    return f


@dataclass
class Envelope:
    lo: np.ndarray
    hi: np.ndarray
    tangent: np.ndarray
    grid: np.ndarray


def bound(a, b, k):
    check(k >= 1 and a.shape == b.shape and a.ndim == 1)
    e = np.linspace(0, 1, k + 1)
    p = bridge(a, b, e)
    d = np.log(a) - np.log(b)
    m = p @ d
    check((np.diff(m) >= -2e-13).all())
    value = p.max(axis=0)
    width = np.ptp(d) ** 2 / (32 * k * k)
    grid = np.minimum(1, value * np.exp(width))
    # All endpoints are included. A repeated slope can occur only in a constant
    # law, or below floating-point resolution. The clipping here is a numerical guard.
    left = np.minimum(np.maximum(np.searchsorted(np.maximum.accumulate(m), d) - 1, 0), k - 1)
    j = np.arange(len(a))
    first = p[left, j] * np.exp((d - m[left]) / k)
    last = p[left + 1, j] * np.exp((m[left + 1] - d) / k)
    upper = np.where((d <= m[0]) | (d >= m[-1]), value, np.minimum(first, last))
    check((upper >= value - 1e-12).all())
    return Envelope(value, np.minimum(upper, grid), upper, grid)


def peak(a, b, indices):
    """Independent root by monotone bisection at selected coordinates."""
    check(a.ndim == 1 and a.shape == b.shape)
    idx = np.asarray(indices, "i")
    check(idx.ndim == 1 and idx.min() >= 0 and idx.max() < len(a))
    d = np.log(a) - np.log(b)
    low = np.zeros(len(idx))
    high = np.ones(len(idx))
    for _ in range(52):
        x = (low + high) * 0.5
        slopes = bridge(a, b, x) @ d
        left = slopes < d[idx]
        low = np.where(left, x, low)
        high = np.where(left, high, x)
    time = (low + high) * 0.5
    return bridge(a, b, time)[np.arange(len(idx)), idx], time


def check_law(a, b, count=8):
    x, y = prepare(a), prepare(b)
    p = trajectory(x, y)
    exact = bridge(x, y, np.linspace(0, 1, K + 1))
    discrepancy = float(np.max(abs(p - exact)))
    d = np.log(x) - np.log(y)
    h = 1e-5
    at = np.array([0.125, 0.75, 0.9375])
    z = bridge(x, y, at)
    derivative = z * (d - (z @ d)[:, None])
    fd = (bridge(x, y, at + h) - bridge(x, y, at - h)) / (2 * h)
    residual = float(np.max(abs(derivative - fd)))
    cancel = p.max(0) - np.maximum(x, y)
    ids = np.unique(
        np.r_[
            np.linspace(0, len(x) - 1, min(count, len(x)), dtype="i"),
            int(cancel.argmax()),
            int(x.argmax()),
            int(y.argmax()),
        ]
    )
    greatest, where = peak(x, y, ids)
    check(discrepancy <= 1e-12 and residual <= 2e-6 and np.max(abs(p.sum(1) - 1)) <= 1e-12)
    out = dict(
        dyadic=discrepancy,
        derivative=residual,
        visible=float(cancel[:-1].sum()),
        tested=len(ids),
        interior=int(((where > 1e-7) & (where < 1 - 1e-7)).sum()),
    )
    for k in (1, *STAGES):
        v = bound(x, y, k)
        check(
            (greatest >= v.lo[ids] - 1e-12).all()
            and (greatest <= v.tangent[ids] + 1e-12).all()
            and (greatest <= v.grid[ids] + 1e-12).all()
        )
        out["miss" + str(k)] = float(np.max(greatest - v.lo[ids]))
        out["bound" + str(k)] = float(np.max(v.hi - v.lo))
    return out


def words(address, channels):
    check(address.ndim == 1 and channels.shape[0] == len(address) + 1 and address.min() >= -1)
    n = int(address.max() + 1)
    dst = np.zeros((n + 1, *channels.shape[1:]), "d")
    np.add.at(dst, np.where(address >= 0, address, n), channels[:-1])
    dst[-1] += channels[-1]
    check(np.allclose(dst.sum(0), channels.astype("d").sum(0), rtol=1e-10, atol=1e-10))
    return dst
