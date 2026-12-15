"""Reference adaptations for one specified, unmasked, full-book attention response.

Attention Matching, https://arxiv.org/abs/2602.16284 sections 3 and C
KV-Surgeon, https://arxiv.org/abs/2610.25933 algorithm 1 and appendix B
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, lstsq

from .tangent import Memory, Signal, mass_features


@dataclass(frozen=True)
class Survey:
    target: Signal
    columns: np.ndarray
    s: np.ndarray
    rms: np.ndarray
    removal: np.ndarray


def survey(q, source, block=64):
    """Reuse the normalized exponentials for both importance measures and the refits."""
    n, m, d = len(q), len(source.k), source.v.shape[1]
    if not n or m < 2 or block < 1 or np.any(source.b != 0):
        raise ValueError("An unweighted source with at least two positions is required")
    y, z = np.empty((n, d)), np.empty(n)
    velocity, slope = np.empty_like(y), np.empty_like(z)
    phi, normalizer = np.empty((n, m), "f"), np.empty(n)
    mass, disruption = np.zeros(m), np.zeros(m)
    v = source.v.astype(float)
    vv = np.sum(v * v, axis=1)
    for i in range(0, n, block):
        part = slice(i, i + block)
        x, p, total, z[part] = mass_features(q[part], source)
        phi[part] = p
        normalizer[part] = total
        p /= total[:, None]
        o = p @ v
        y[part] = o
        slope[part] = np.einsum("ij,ij->i", p, x)
        x -= slope[part, None]
        x *= p
        velocity[part] = x @ v
        mass += np.einsum("ij,ij->j", p, p)
        # Numerically stable leave-one-out scores for the occasional saturated row.
        large = np.nonzero(p.max(axis=1) > 1 - 1e-6)[0]
        if len(large):
            winners = p[large].argmax(axis=1)
            for a, j in zip(large, winners, strict=True):
                keep = p[a].copy()
                keep[j] = 0
                if keep.sum() <= 0:
                    raise ArithmeticError("Saturated leave-one-out row")
                diff = o[a] - (keep / keep.sum()) @ v
                disruption[j] += diff @ diff
                p[a, j] = 0
        distance = o @ v.T
        distance *= -2
        distance += vv
        distance += np.sum(o * o, axis=1)[:, None]
        np.maximum(distance, 0, out=distance)
        p /= 1 - p
        p *= p
        disruption += np.einsum("ij,ij->j", p, distance)
    return Survey(Signal(y, z, velocity, slope), phi, normalizer, np.sqrt(mass / n), disruption)


def best(score, n):
    if n < 1 or n > len(score):
        raise ValueError("Invalid subset size")
    return np.argsort(-score, kind="stable")[:n]


def design(data, chosen):
    return data.columns[:, chosen].astype(float) / data.s[:, None]


def eliminate(p, y, t, ridge, block=32):
    """Reverse least squares. The inverse downdate is a Schur complement."""
    if not (1 <= t <= p.shape[1] and ridge > 0 and block > 0):
        raise ValueError("Invalid elimination")
    g = p.T @ p
    g.flat[:: len(g) + 1] += ridge
    inv = cho_solve(cho_factor(g), np.eye(len(g)))
    coeff = inv @ (p.T @ y)
    keep = np.arange(len(g))
    while len(keep) > t:
        if np.min(inv.diagonal()) <= 0:
            raise ArithmeticError("Unstable inverse")
        order = np.argsort(np.sum(coeff * coeff, axis=1) / inv.diagonal(), kind="stable")
        drop = order[: min(block, len(keep) - t)]
        rest = np.delete(np.arange(len(keep)), drop)
        keep = keep[rest]
        cross = inv[np.ix_(drop, rest)]
        delta = cho_solve(cho_factor(inv[np.ix_(drop, drop)]), cross).T
        coeff = coeff[rest] - delta @ coeff[drop]
        inv = inv[np.ix_(rest, rest)] - delta @ cross
        inv = (inv + inv.T) * 0.5
    return keep, coeff, inv


def surgeon(data, t):
    n = len(data.removal)
    if t > 0.3 * n:
        return best(data.removal, t), True
    pool = best(data.removal, min(n, 4 * t))
    x = design(data, pool)
    y = data.target.y
    gamma = np.sqrt(np.mean(np.sum(y * y, axis=1)))
    rhs = np.column_stack((y, np.full(len(y), gamma)))
    idx, _, _ = eliminate(x, rhs, t, 0.01 * np.sum(x * x) / x.shape[1])
    return pool[idx], False


def linear(x, y):
    result, _, _, _ = lstsq(x, y, lapack_driver="gelsy")
    if not np.isfinite(result).all():
        raise ArithmeticError("Non-finite least squares solution")
    return result


def nonnegative(x, s, lower=-3.0, upper=3.0, iterations=2):
    lo, hi = np.exp([lower, upper])
    w = np.clip(linear(x, s), lo, hi)
    if iterations:
        gram = x.T @ x
        rhs = x.T @ s
        u = np.full(len(w), 1 / np.sqrt(len(w)))
        for _ in range(3):
            u = gram @ u
            u /= np.linalg.norm(u)
        step = 1 / (u @ gram @ u)
        for _ in range(iterations):
            w = np.clip(w + step * (rhs - gram @ w), lo, hi)
    return w


def pursuit(data, t):
    """Periodic correlation pursuit with no revisits and a bounded refill allowance."""
    matrix = data.columns
    n = matrix.shape[1]
    if not 1 <= t <= n:
        raise ValueError("Invalid support")
    available = np.ones(n, bool)
    rejected = []
    active = np.array([], np.int64)
    r = data.s
    for _step in range(2 * ((t + 7) // 8)):
        amount = min(8, t - len(active), int(available.sum()))
        if not amount:
            break
        # The residual is unchanged between the two adjacent 4-column selections.
        z = np.ascontiguousarray(r, "f") @ matrix
        z[~available] = -np.inf
        pick = best(z, amount)
        available[pick] = False
        active = np.r_[active, pick]
        x = matrix[:, active].astype(float)
        w = linear(x, data.s)
        plus = w >= np.exp(-7)
        rejected.extend(active[~plus].tolist())
        active = active[plus]
        w = np.minimum(w[plus], np.exp(7))
        r = data.s - x[:, plus] @ w
        if len(active) == t:
            return active, w, len(rejected), 0
    gap = t - len(active)
    if gap:
        active = np.r_[active, rejected[-gap:]].astype(np.int64)
    if len(active) != t or len(set(active)) != t:
        raise ArithmeticError("Pursuit failed to fill the budget")
    w = nonnegative(matrix[:, active].astype(float), data.s, -7, 7, 0)
    return active, w, len(rejected), gap


def refit(source, data, support, w=None, relative=False):
    """A wider-box, relative-mass variant is deliberately separate from published controls."""
    a = data.columns[:, support].astype(float)
    if relative:
        w = nonnegative(a / data.s[:, None], np.ones(len(a)), -7, 12)
        w = w * (len(source.k) / w.sum())
    elif w is None:
        w = nonnegative(a, data.s)
    a *= w
    a /= a.sum(1, keepdims=True)
    values = linear(a, data.target.y)
    return Memory(source.k[support], np.log(w), values)
