"""Double-precision reference for the constrained moment flow in THEORY §§622–625.

Each row of P uses the normalization of the *entire* original interior.
These routines take one head at a time. Production fitting is separate.
"""

from dataclasses import dataclass

import numpy as np


def matrix(x):
    v = np.asarray(x, dtype=np.float64)
    if v.ndim != 2 or min(v.shape) < 1 or not np.isfinite(v).all():
        raise ValueError("A finite nonempty matrix is required")
    return v


def lift(v):
    x = matrix(v)
    return np.column_stack((np.ones(len(x)), x))


def box(v):
    v = matrix(v)
    lo = v.min(axis=0)
    hi = v.max(axis=0)
    return (hi + lo) / 2.0, np.where(hi > lo, (hi - lo) / 2.0, 1.0)


def norm2(x):
    """Squared row norm, one weight for mass and one for the entire message."""
    if x.shape[-1] < 2:
        raise ValueError("At least one message coordinate is required")
    return x[..., 0] ** 2 + np.mean(x[..., 1:] ** 2, axis=-1)


def project(x):
    """Closest admissible added mass and message, independent across rows."""
    x = matrix(x)
    norm2(x)
    d = x.shape[1] - 1
    s, y = x[:, :1], x[:, 1:]
    desc = np.sort(np.abs(y), axis=-1)[:, ::-1]
    sums = np.column_stack((np.zeros(len(x)), np.cumsum(desc, axis=-1)))
    a = np.maximum(0, ((d * s + sums) / (d + np.arange(d + 1))).max(axis=1, keepdims=True))
    return np.column_stack((a, np.clip(y, -a, a)))


def keep_indices(length, keep):
    k = np.asarray(keep)
    if (
        k.ndim != 1
        or k.dtype.kind not in "iu"
        or not len(k)
        or k.min() < 0
        or k.max() >= length
        or len(np.unique(k)) != len(k)
    ):
        raise ValueError("Invalid subset of positions")
    return k


@dataclass(frozen=True)
class Problem:
    """Fixed signed design, target and positive loss weights for one head."""

    a: np.ndarray
    b: np.ndarray
    w: np.ndarray
    x0: np.ndarray

    def __post_init__(self):
        a, b, w, x = (matrix(v) for v in (self.a, self.b, self.w, self.x0))
        if (
            a.shape != (len(b), len(x))
            or b.shape[1] != x.shape[1]
            or b.shape[1] < 2
            or w.shape != (len(b), 1)
            or np.min(w) <= 0
        ):
            raise ValueError("Incompatible moment arrays or nonpositive weights")
        for key, value in zip(("a", "b", "w", "x0"), (a, b, w, x), strict=True):
            object.__setattr__(self, key, value)

    def loss(self, x):
        return 0.5 * float(self.w[:, 0] @ norm2(self.a @ x - self.b))

    @property
    def diagonal(self):
        absolute = np.abs(self.a)
        return absolute.T @ (self.w * absolute.sum(axis=1, keepdims=True))

    def flow(self, x):
        g = self.a.T @ (self.w * (self.b - self.a @ x))
        d = self.diagonal
        return np.divide(g, d, out=np.zeros_like(g), where=d > 0)

    def euler(self, n=1, dt=1.0, constrain=True):
        if not (isinstance(n, int) and n >= 0 and np.isfinite(dt) and 0 < dt <= 1):
            raise ValueError("Invalid iteration count or step")
        x = self.x0
        for _ in range(n):
            x = x + dt * self.flow(x)
            if constrain:
                x = self.x0 + project(x - self.x0)
        return x

    def exact(self, t):
        """Continuous unconstrained solution by diagonalization, including zero modes."""
        if not np.isfinite(t) or t < 0:
            raise ValueError("Time must be finite and nonnegative")
        d = self.diagonal
        sd = np.sqrt(np.where(d > 0, d, 1.0))
        a = self.a / sd.T
        lam, u = np.linalg.eigh(a.T @ (self.w * a))
        factors = np.divide(-np.expm1(-t * lam), lam, out=np.full_like(lam, t), where=lam != 0)
        f = sd * self.flow(self.x0)
        return self.x0 + (u * factors) @ (u.T @ f) / sd


def system(prob, values, keep, power=1, dp=None, scale=0.5, floor=2.0**-20):
    """Construct an ordinary or derivative-augmented problem from a full softmax."""
    p, v = matrix(prob), matrix(values)
    j = keep_indices(len(v), keep)
    if (
        p.shape[1] != len(v)
        or np.min(p) < 0
        or np.max(np.abs(p.sum(axis=1) - 1.0)) > 1e-10
        or power not in (0, 1, 2)
        or not (0 < floor <= 1)
        or not (np.isfinite(scale) and scale > 0)
    ):
        raise ValueError("Invalid probability matrix, scaling or weight choice")
    center, radius = box(v)
    signal = lift((v - center) / radius)
    a = p[:, j]
    b = p @ signal
    w = np.maximum(a.sum(axis=1, keepdims=True), floor) ** (-power)
    if dp is not None:
        grad = matrix(dp)
        if grad.shape != p.shape or np.max(np.abs(grad.sum(axis=1))) > 1e-10:
            raise ValueError("Invalid probability derivative")
        a = np.vstack((a, scale * grad[:, j]))
        b = np.vstack((b, scale * (grad @ signal)))
        w = np.vstack((w, w))
    return Problem(a, b, w, signal[j])


def direct(prob, signal, keep, weights):
    """Form the dense retained-by-omitted table explicitly without target subtraction."""
    p, x, w = map(matrix, (prob, signal, weights))
    j = keep_indices(len(x), keep)
    if p.shape[1] != len(x) or w.shape != (len(p), 1) or np.any(w <= 0):
        raise ValueError("Invalid dense redistribution arrays")
    other = np.ones(len(x), dtype=bool)
    other[j] = False
    retained = p[:, j]
    table = (retained.T * w.T) @ p[:, other]
    d = np.sum((retained.T * w.T) * retained.sum(axis=1), axis=1, keepdims=True)
    table = np.divide(table, d, out=np.zeros_like(table), where=d > 0)
    return x[j] + table @ x[other], table


def decode(x, values):
    center, radius = box(values)
    x = matrix(x)
    if np.min(x[:, 0]) <= 0 or x.shape[1] != len(radius) + 1:
        raise ValueError("Invalid coefficients")
    return np.log(x[:, 0]), center + radius * (x[:, 1:] / x[:, :1])
