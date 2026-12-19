"""Conditional rank updates using only replies purchased for this request."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from .reading_budget import log_wait

DEPTHS = (4, 8, 16, 24, 32, 48, 64, 96)
VIEWS = (*DEPTHS, "initial")
NAMES = ("linear", "tree", "blend")


def select(order, width):
    """The first 32 original proposals are explicitly included in the union."""
    o = np.asarray(order)
    if o.ndim != 2 or not o.size or o.shape[1] != 96 or o.dtype.kind not in "ui" or o.min() < 0:
        raise ValueError("Check shortlist")
    if width == "initial":
        k = np.argsort(o, axis=1, kind="stable")[:, :32]
        if not (np.take_along_axis(o, k, 1) == np.arange(32)).all():
            raise ValueError("Missing address")
        return k
    if width not in DEPTHS:
        raise ValueError("Unsupported purchase")
    return np.broadcast_to(np.arange(width), (len(o), width))


def validate(a, w, k):
    a = np.asarray(a, "d")
    w = np.asarray(w)
    k = np.asarray(k)
    if (
        a.ndim != 2
        or not a.size
        or not np.isfinite(a).all()
        or a.shape != w.shape
        or w.min() < 1
        or not np.isfinite(w).all()
        or k.ndim != 2
        or k.shape[0] != len(a)
        or not k.size
        or k.dtype.kind not in "ui"
        or k.min() < 0
        or k.max() >= a.shape[1]
        or np.any(np.diff(np.sort(k, axis=1), axis=1) == 0)
    ):
        raise ValueError("Invalid address map or scores")
    return a, w, k


def features(a, w, k, v):
    """a and w cover the entire ledger. Each v entry pays for one address k."""
    a, w, k = validate(a, w, k)
    v = np.asarray(v, "d")
    if k.shape != v.shape or not np.isfinite(v).all():
        raise ValueError("Missing paid score")
    x = np.take_along_axis(a, k, axis=1)
    u = log_wait(np.take_along_axis(w, k, 1), 1024.0)
    span = np.full(k.shape, np.log(k.shape[1]))
    columns = [x, u, v, span, np.log1p(k), k >= 32, x - a.max(1, keepdims=True)]
    for z in (x, v):
        high = z.max(1, keepdims=True)
        sdev = z.std(1, keepdims=True)
        gap = z - high
        centered = z - z.mean(1, keepdims=True)
        # Exclude this address from its strongest opponent.
        top = np.partition(z, -2, axis=1)[:, -2:]
        second = top.min(1, keepdims=True)
        left = np.where(z == high, second, high)
        columns.extend(
            [
                gap,
                centered,
                centered / (sdev + 0.3),
                z - left,
                z - logsumexp(z, axis=1, keepdims=True),
                np.broadcast_to(sdev, z.shape),
                np.broadcast_to(high, z.shape),
            ]
        )
    columns.extend([x * v, x * u, v * u, x * span, v * span])
    return np.stack(columns, axis=2).astype("f")


@dataclass
class Linear:
    mu: np.ndarray
    scale: np.ndarray
    beta: np.ndarray

    def change(self, x):
        return ((x - self.mu) / self.scale).clip(-8, 8) @ self.beta[:-1] + self.beta[-1]

    def dump(self, path):
        np.savez(path, mu=self.mu, scale=self.scale, beta=self.beta)

    @classmethod
    def load(cls, path):
        with np.load(path) as f:
            return cls(**dict(f))


def regress(features, offset, target, weights, penalty=12.0, steps=180):
    x = np.asarray(features, "d")
    a = np.asarray(offset, "d")
    y = np.asarray(target, "d")
    w = np.asarray(weights, "d")
    if (
        x.ndim != 2
        or not x.size
        or a.shape != y.shape
        or w.shape != a.shape
        or a.shape != (len(x),)
        or not np.isfinite(x).all()
        or not np.isfinite(a + y + w).all()
        or w.min() <= 0
        or y.min() < 0
        or y.max() > 1
        or penalty <= 0
    ):
        raise ValueError("Check examples")
    mu = np.average(x, weights=w, axis=0)
    scale = np.sqrt(np.average((x - mu) ** 2, axis=0, weights=w)).clip(min=1e-6)
    design = np.column_stack([((x - mu) / scale).clip(-8, 8), np.ones(len(x))])

    def f(z):
        p = a + design @ z
        loss = w @ (np.logaddexp(p, 0) - y * p)
        v = z.copy()
        v[-1] *= 0.01
        return float(loss + 0.5 * penalty * (v @ z)), design.T @ (w * (expit(p) - y)) + penalty * v

    r = minimize(
        f,
        np.zeros(design.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": steps, "ftol": 2e-10, "gtol": 1e-5},
    )
    if not np.isfinite(r.x).all() or not r.success and np.max(np.abs(r.jac)) > 0.2:
        raise ArithmeticError(str(r.message))
    return Linear(mu, scale, r.x)


class Adjust:
    def __init__(self, linear=None, tree=None):
        self.linear = linear
        self.tree = tree

    def change(self, x, rule):
        if rule not in NAMES:
            raise ValueError(rule)
        point = 0.0
        if rule in ("linear", "blend"):
            point = self.linear.change(x)
        if rule in ("tree", "blend"):
            z = x.reshape(-1, x.shape[-1])
            point = point + self.tree.predict(
                z, prediction_type="RawFormulaVal", thread_count=1
            ).reshape(x.shape[:-1])
        return point * (0.5 if rule == "blend" else 1.0)


def update(prior, addresses, delta, strength=1.0):
    y = np.array(prior, dtype="d", copy=True)
    k = np.asarray(addresses)
    if (
        y.ndim != 2
        or not y.size
        or k.ndim != 2
        or not k.size
        or k.shape != np.shape(delta)
        or k.shape[0] != len(y)
        or k.dtype.kind not in "ui"
        or k.min() < 0
        or k.max() >= y.shape[1]
        or not np.isfinite(delta).all()
        or not np.isfinite(y).all()
        or not (0 <= strength <= 2)
        or np.any(np.diff(np.sort(k, axis=1), axis=1) == 0)
    ):
        raise ValueError("Invalid paid change")
    y[np.arange(len(y))[:, None], k] += np.asarray(delta, "d") * strength
    return y
