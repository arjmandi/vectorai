"""Positive question responses, entropy-regularized joint evidence and KL decision bounds."""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp, softmax, xlogy


def _positive(a, ndim):
    a = np.asarray(a, dtype=float)
    if a.ndim != ndim or not a.size or not np.isfinite(a).all() or a.min() <= 0:
        raise ValueError("Expected finite positive coefficients")
    return a


def _unit(a):
    s = _positive(a, 1)
    if not np.isfinite(s.sum()):
        raise ValueError("Nonfinite mass")
    return s / s.sum()


def partition(dual, k, log_r, temp):
    return logsumexp(log_r + k @ dual / temp)


def primal(x, k, log_r, w, temp):
    return w @ np.log(x @ k) - temp * (xlogy(x, x).sum() - x @ log_r)


def dual_value(u, k, log_r, w, temp):
    return temp * partition(u, k, log_r, temp) - w @ (1 + np.log(u / w))


@dataclass(frozen=True)
class Solution:
    p: np.ndarray
    u: np.ndarray
    value: float
    gap: float
    iters: int
    start: np.ndarray


def solve(kernel, prior, importance, temp=0.25, tol=1e-10, steps=32):
    """Newton in log dual coordinates with backtracking. The duality gap controls error."""
    k = _positive(kernel, 2)
    r, w = _unit(prior), _unit(importance)
    if k.shape != (len(r), len(w)):
        raise ValueError("Shape mismatch")
    if (
        not isinstance(steps, (int, np.integer))
        or steps < 0
        or not np.isfinite([temp, tol]).all()
        or temp <= 0
        or tol < 0
    ):
        raise ValueError("Invalid scale or termination condition")
    log_r = np.log(r)
    v = np.log(w / (r @ k))
    for it in range(steps + 1):
        u = np.exp(v)
        force = k * u
        logits = log_r + force.sum(1) / temp
        p = softmax(logits)
        if it == 0:
            start = p.copy()
        mean = p @ force
        # Exact identity for this dual-induced p, including when some p round to zero.
        gap = max(0.0, float(w @ (mean / w - 1 - np.log(mean / w))))
        if gap <= tol or it == steps:
            break
        grad = mean - w
        a = force - mean
        hessian = np.diag(mean) + (a.T * p) @ a / temp
        delta = np.linalg.solve(hessian, grad)
        descent = grad @ delta
        now = temp * logsumexp(logits) - w @ v
        step = 1.0
        for _ in range(40):
            test = v - step * delta
            if test.max() < 700:
                cost = temp * partition(np.exp(test), k, log_r, temp) - w @ test
                if cost <= now - step * 0.1 * descent + 2e-14:
                    v = test
                    break
            step *= 0.5
        else:
            break
    return Solution(p, u, float(primal(p, k, log_r, w, temp)), gap, it, start)


def partial(solution, known, prior, observed, upper, temp):
    """Lift a restricted solution to the full book and bound KL(p_lifted || p_opt).

    Every unexamined row may independently reach its supplied componentwise upper
    bound. This routine charges that worst case. The solution and temperature
    must belong to the same restricted instance. See checked_partial for validation.
    """
    sub = np.asarray(prior, float)
    keep = np.asarray(observed, bool)
    p = np.zeros(len(sub))
    p[keep] = solution.p
    if keep.all():
        return p, solution.gap / temp
    a = partition(solution.u, known, np.log(sub[keep]), temp)
    b = partition(solution.u, upper, np.log(sub[~keep]), temp)
    return p, float(solution.gap / temp + np.logaddexp(0.0, b - a))


def checked_partial(known, prior, observed, upper, importance, temp=0.25, **kwargs):
    r, w = _unit(prior), _unit(importance)
    keep = np.asarray(observed)
    x = _positive(known, 2)
    if keep.dtype != bool or keep.shape != r.shape or x.shape != (keep.sum(), w.size):
        raise ValueError("Wrong rows")
    if not keep.all():
        upper = _positive(upper, 2)
        if upper.shape != (len(r) - keep.sum(), w.size):
            raise ValueError("Wrong number of envelopes")
    solution = solve(x, r[keep], w, temp, **kwargs)
    return partial(solution, x, r, keep, upper, temp)


def flip_price(removed, added, regret):
    """Minimum reverse KL for a competing set to lead by at least regret.

    Vectorized in the number of exchanges. The values use natural logarithms.
    """
    a, b = np.broadcast_arrays(np.asarray(removed, float), np.asarray(added, float))
    c = 1 - a - b
    if (
        not np.isfinite(a + b).all()
        or not 0 <= regret < 1
        or np.any(a < 0)
        or np.any(b < 0)
        or np.any(c < -1e-12)
    ):
        raise ValueError("Invalid mass or margin")
    c = np.maximum(0, c)
    # Take h = t / (1 + t * regret). On 0 <= h <= 1 differentiate
    # a log(1+h) + b log(1-h) - log(1-regret*h).
    r = regret
    start = r + a - b
    slope = a + b + r * (a - b)
    # Expanded numerator = start - slope*h - r*c*h*h.
    root = np.sqrt(np.maximum(0, slope * slope + 4 * r * c * np.maximum(0, start)))
    divisor = np.where(start > 0, slope + root, 1.0)
    h = np.where(start > 0, 2 * start / divisor, 0)
    h = np.clip(h, 0, 1)
    # Avoid a rounded endpoint if the mass in the added set is tiny.
    h = np.where(b > 0, np.minimum(h, np.nextafter(1.0, 0.0)), h)
    return np.maximum(0, a * np.log1p(h) + xlogy(b, 1 - h) - np.log1p(-r * h))


def threshold(p, cuts=(1, 3, 5, 8), regret=0.0):
    """KL radius to the nearest violation of any top set for the stated prefix sizes."""
    p = np.asarray(p, float)
    if (
        p.ndim != 1
        or not len(p)
        or not np.isfinite(p).all()
        or np.any(p < 0)
        or abs(p.sum() - 1) > 1e-9
        or not 0 <= regret < 1
    ):
        raise ValueError("Invalid nominal distribution or target")
    p = np.sort(p / p.sum())[::-1]
    result = []
    for size in cuts:
        if not isinstance(size, (int, np.integer)) or not 0 < size <= len(p):
            raise ValueError("Invalid prefix")
        count = min(size, len(p) - size)
        if not count:
            result.append(np.inf)
            continue
        a = p[size - count : size][::-1].cumsum()
        b = p[size : size + count].cumsum()
        result.append(flip_price(a, b, regret).min())
    return np.asarray(result)


def decide(p, radius, cuts=(1, 3, 5, 8), regret=0.0, cushion=2e-10):
    if not 0 <= radius < np.inf or not 0 <= cushion < np.inf:
        raise ValueError("Bad error radius")
    return threshold(p, cuts, regret) > radius + cushion
