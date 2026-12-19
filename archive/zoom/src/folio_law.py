"""Reference computations for one independently writable attention bank (float64)."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Field:
    log_mass: np.ndarray
    slope: np.ndarray
    prob: np.ndarray
    rate: np.ndarray

    def restrict(self, indices, weight):
        """Return relative mass, its derivative and normalized weights."""
        if weight.shape != (len(indices),) or not np.isfinite(weight).all() or np.any(weight <= 0):
            raise ValueError("Mass must have one positive weight per key")
        if (
            np.unique(indices).size != len(indices)
            or len(indices) == 0
            or np.min(indices) < 0
            or np.max(indices) >= self.prob.shape[1]
        ):
            raise ValueError("Invalid subset of positions")
        p = self.prob[:, indices] * weight
        d = self.rate[:, indices] * weight
        ratio = p.sum(1, keepdims=True)
        slope = d.sum(1, keepdims=True)
        if not (ratio > 0).all():
            raise ArithmeticError("Lost mass")
        h = p / ratio
        return ratio, slope, h, (d - slope * h) / ratio


def field(logits, t=1.0, bias=0.0):
    """The strength t scales the query, never the log multiplicities."""
    x = np.asarray(logits, dtype=float)
    b = np.asarray(bias, dtype=float)
    if x.ndim != 2 or min(x.shape) == 0 or b.shape not in ((), (x.shape[1],)):
        raise ValueError("Expected query by key scores and one bias per key")
    z = t * x + b
    if not np.isfinite(z).all():
        raise ValueError("Invalid logits")
    c = z.max(1, keepdims=True)
    y = np.exp(z - c)
    s = y.sum(1, keepdims=True)
    p = y / s
    m = (p * x).sum(1, keepdims=True)
    return Field(c + np.log(s), m, p, p * (x - m))


def discrepancy(x, v, j, w, vc, other, value):
    """Compare two complete heads by brute force, then by the two-term formula."""
    logw = np.log(w)
    a = field(x)
    b = field(x[:, j], bias=logw)
    c = field(other)
    y = a.prob @ v
    yhat = b.prob @ vc
    u = c.prob @ value
    r = np.exp(a.log_mass - np.logaddexp(a.log_mass, c.log_mass))
    rh = np.exp(b.log_mass - np.logaddexp(b.log_mass, c.log_mass))
    predicted = rh * (yhat - y) + (rh - r) * (y - u)
    bound = rh * np.linalg.norm(yhat - y, axis=1, keepdims=True)
    bound += np.tanh(np.abs(a.log_mass - b.log_mass) / 4) * np.linalg.norm(
        y - u, axis=1, keepdims=True
    )
    exact = field(np.column_stack([x, other])).prob @ np.vstack([v, value])
    new = field(np.column_stack([x[:, j] + logw, other])).prob @ np.vstack([vc, value])
    return new - exact, predicted, bound


def fit_values(h, d, y, g, anchor, step, ridge):
    """Reference solution using the tall least-squares system, avoiding normal equations."""
    if not np.isfinite([step, ridge]).all() or step < 0 or ridge <= 0:
        raise ValueError("Invalid scale or penalty")
    a = np.vstack([h, step * d, np.sqrt(ridge) * np.eye(h.shape[1])])
    b = np.vstack([y, step * g, np.sqrt(ridge) * anchor])
    return np.linalg.lstsq(a, b, rcond=None)[0]


def fit_mass(p, d, step, low, high):
    from scipy.optimize import lsq_linear

    a = np.vstack([p, step * d])
    b = np.repeat([1.0, 0.0], len(p))
    result = lsq_linear(a, b, bounds=(low, high), tol=1e-12, method="bvls", max_iter=4096)
    if not result.success:
        raise ArithmeticError("Constrained mass fit did not converge")
    return result.x
