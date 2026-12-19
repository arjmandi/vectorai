"""Conditional predictions under a finite response law. Unpaid observations remain missing."""

import numpy as np
from scipy.special import expit, logit
from scipy.stats import qmc


def statistics(x):
    """Match the six statistics computed on the real reviewer scores for all scenarios."""
    x = np.asarray(x, "f")
    if x.ndim != 3 or not x.size or not np.isfinite(x).all():
        raise ValueError("Check scenario matrix")
    mean = x.mean(2, keepdims=True)
    z = (x - mean) / np.maximum(x.std(2, keepdims=True), 1e-6)
    rank = np.argsort(np.argsort(-x, axis=2, kind="stable"), axis=2, kind="stable")
    out = np.empty((*x.shape, 6), "f")
    out[:, :, :, 0] = x
    out[:, :, :, 1] = x - x.max(2, keepdims=True)
    out[:, :, :, 2] = z
    out[:, :, :, 3] = rank
    out[:, :, :, 4] = mean
    out[:, :, :, 5] = z.max(2, keepdims=True)
    return out


class Imputer:
    def __init__(self, masses, values, seed=8237):
        a, b = np.asarray(masses, "d"), np.asarray(values, "d")
        if (
            a.ndim != 3
            or not a.size
            or b.shape != (a.shape[-1],)
            or np.any(a < 0)
            or not np.isfinite(b).all()
            or not np.allclose(a.sum(2), 1, rtol=0, atol=1e-10)
            or np.any(np.diff(b) < 0)
        ):
            raise ValueError("Check predictive distribution")
        self.shape = a.shape[:2]
        self.levels = b
        self.cdf = a.cumsum(2)[:, :, :-1]
        self.mean = (a @ b).astype("f")
        self.seed = seed

    def draws(self, kind):
        if kind == "mean":
            yield self.mean[None].copy()
            return
        if kind == "median":
            grid = np.full((1, self.shape[1]), 0.5)
        else:
            amount = int(kind)
            if amount < 1 or amount > 65536 or amount & (amount - 1):
                raise ValueError("Expected a finite power of two")
            grid = qmc.Sobol(self.shape[1], scramble=True, seed=self.seed).random_base2(
                amount.bit_length() - 1
            )
        for t in range(0, len(grid), 16):
            u = grid[t : t + 16, None, :]
            k = np.zeros((len(u), *self.shape), "i")
            for c in np.moveaxis(self.cdf, 2, 0):
                k += u >= c[None, :, :]
            yield self.levels[k].astype("f")

    def complete(self, observations, paid, kind):
        if (
            paid.shape != self.shape
            or paid.dtype != bool
            or observations.shape != self.shape
            or not np.isfinite(observations[paid]).all()
        ):
            raise ValueError("Check purchased observations")
        if paid.all():
            yield observations.astype("f")[None]
            return
        for draws in self.draws(kind):
            draws[:, paid] = observations[paid]
            yield draws


class Teacher:
    def __init__(self, tree, design, width):
        n, p, d = design.shape
        if (
            not n
            or not 1 <= width <= p
            or tree.width != d + 7
            or tree.last != 6
            or not np.isfinite(design).all()
        ):
            raise ValueError("Unexpected reader design")
        self.n = n
        self.width = width
        fixed = np.empty((n * width, d + 1), "f")
        fixed[:, :-1] = design[:, :width].reshape(-1, d)
        fixed[:, -1] = 1.0
        self.respond = tree.specialize(fixed)
        self.tail = np.zeros((n, p), "d")
        if width < p:
            x = np.zeros((n * (p - width), d + 7), "f")
            x[:, :d] = design[:, width:].reshape(-1, d)
            v = tree.model.predict(x, prediction_type="RawFormulaVal", thread_count=1)
            self.tail[:, width:] = expit(np.asarray(v).reshape(n, p - width))

    def predict(self, imputer, observations, paid, kind):
        if paid.shape != (self.n, self.width):
            raise ValueError("Check mask")
        out = self.tail.copy()
        head = out[:, : self.width]
        size = 0
        for scores in imputer.complete(observations, paid, kind):
            y = self.respond(statistics(scores).reshape(len(scores), -1, 6))
            head += expit(y).sum(0).reshape(head.shape)
            size += len(scores)
        head /= size
        return out


def fuse(posterior, other, paid, mode, weight):
    if (
        posterior.ndim != 2
        or posterior.shape != other.shape
        or not 0 <= weight <= 1
        or paid.ndim != 2
        or paid.shape[0] != len(other)
        or paid.shape[1] > other.shape[1]
        or paid.dtype != bool
        or np.any((posterior < 0) | (posterior > 1))
        or not np.isfinite(posterior + other).all()
    ):
        raise ValueError("Check conditional probabilities")
    p = expit(other)
    if mode == "paid":
        visits = np.zeros_like(p, dtype=bool)
        visits[:, : paid.shape[1]] = paid
        posterior = np.where(visits, posterior, p)
    elif mode != "all":
        raise ValueError("Unknown combination")
    return logit(np.clip(weight * posterior + (1.0 - weight) * p, 1e-12, 1.0 - 1e-12))
