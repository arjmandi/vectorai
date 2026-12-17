"""Column prices and a coupled continuous field with one destination per chapter."""

from dataclasses import dataclass

import numpy as np

from .portrait import ensure


@dataclass
class Assignment:
    u: np.ndarray
    prob: np.ndarray
    score: float
    residual: np.ndarray
    bound: float
    iterations: int = 0


def check(z):
    x = np.asarray(z, float)
    ensure(x.ndim == 2 and len(x) == x.shape[1] >= 2 and np.isfinite(x).all())
    return x


def columns(a):
    s = a.max(0)
    b = np.exp(a - s)
    w = b.sum(0)
    return b / w, s + np.log(w)


def at(z, u=None):
    """Value at a fixed dual potential. Returns a lower endpoint and a gap allowance."""
    z = check(z)
    if u is None:
        u = np.zeros(len(z))
    u = np.asarray(u, float)
    ensure(u.shape == (len(z),) and np.isfinite(u).all())
    u = u - u.mean()
    v = z + u[:, None]
    p, w = columns(v)
    r = p.sum(1) - 1
    e = 0.5 * np.abs(r).sum() * (np.ptp(u) + np.ptp(z, axis=0).max())
    score = (np.diag(v) - w).sum()
    return Assignment(u, p, float(score), r, float(e))


def balance(z, u=None, tol=2e-11, limit=120):
    """Newton step for column-normalized scores with a matrix-scaling fallback."""
    z = check(z)
    ensure(0 < tol < 1 and limit >= 1)
    n = len(z)
    x = at(z, u)
    for it in range(limit):
        if abs(x.residual).max() <= tol:
            x.iterations = it
            return x
        p = x.prob
        r = x.residual
        hessian = np.diag(p.sum(1)) - p @ p.T + 1 / n
        try:
            step = np.linalg.solve(hessian, -r)
        except np.linalg.LinAlgError:
            step = np.full(n, np.nan)
        # Bound proposals for a badly conditioned starting state.
        if np.isfinite(step).all():
            step /= max(1.0, np.max(np.abs(step)) / 6.0)
            trial = at(z, x.u + step)
            ok = trial.score >= x.score - 1e-10 and (trial.residual @ trial.residual) < (r @ r)
        else:
            ok = False
        if ok:
            x = trial
        else:
            x = at(z, x.u - np.log(np.maximum(1e-260, p.sum(1))))
    raise ArithmeticError(f"Unresolved row error {np.max(abs(x.residual))}")


def field(p, h):
    """Differentiate the exact coupling along h, with fixed row and column sums."""
    p = check(p)
    h = check(h)
    ensure(
        p.shape == h.shape
        and (p > 0).all()
        and np.max(np.abs(p.sum(0) - 1)) < 2e-9
        and np.max(np.abs(p.sum(1) - 1)) < 2e-9
    )
    n = len(p)
    m = p * h
    a = np.linalg.solve(np.eye(n) - p @ p.T + 1 / n, p @ m.sum(0) - m.sum(1))
    v = h + a[:, None]
    return p * (v - (p * v).sum(0))


def gaps(p, h, j):
    """Separable lower price and first derivative for additions to column j."""
    peak = h.max(axis=1)
    logmass = peak + np.log(np.exp(h - peak[:, None]) @ p)
    return h[:, j] - logmass, h[:, j] - h @ p


def estimate(start, h):
    h = check(h)
    ensure(h.shape == start.prob.shape)
    p = start.prob
    u = np.max(h, axis=0)
    lo = np.trace(h) - np.sum(u + np.log((p * np.exp(h - u)).sum(0)))
    hi = np.trace(h) - np.sum(h * p)
    size = np.sum(np.ptp(h, axis=0) ** 2)
    return dict(
        lower=lo - start.bound,
        upper=hi + np.sqrt(0.5 * start.bound * size),
        floor=lo,
        slope=hi,
        width=size / 8,
    )


def kl(p, q):
    ensure(p.shape == q.shape and (p > 0).all() and (q > 0).all())
    return float((p * (np.log(p) - np.log(q))).sum())
