"""Exact treatment of the time and resolution parameters of the term flow."""

import numpy as np


def transfer(rates, time=None, steps=None):
    """Integral of exp(-rt) or its equally spaced forward Euler sum."""
    r = np.asarray(rates, "d")
    if not np.isfinite(r).all() or (r <= 0).any():
        raise ValueError("Invalid normal frequencies")
    if time is None:
        if steps is not None:
            raise ValueError("Equilibrium is not a finite trajectory")
        return 1.0 / r
    if not np.isfinite(time) or time < 0:
        raise ValueError("Check integration time")
    v = r * time
    if steps is not None:
        if type(steps) is not int or steps <= 0 or np.any(v > steps):
            raise ValueError("Use a nonoscillating uniform forward step")
        with np.errstate(divide="ignore"):
            return -np.expm1(steps * np.log1p(-v / steps)) / r
    return -np.expm1(-v) / r


class Curve:
    def __init__(self, x, d, probes, penalty=1.0):
        x = x.astype("d")
        probes = probes.astype("d")
        d = np.asarray(d, "d")
        if (
            x.shape[0] != len(d)
            or probes.shape[1] != x.shape[1]
            or not x.shape[0]
            or penalty <= 0
            or not np.isfinite(penalty)
        ):
            raise ValueError("Check term path inputs")
        values, u = np.linalg.eigh((x @ x.T).toarray())
        vals = np.maximum(0.0, values)
        self.rates = vals + penalty
        self.left = x.T @ u
        self.right = u.T @ (d - d.mean(0))
        self.distance2 = vals * np.einsum("ni,ni->n", self.right, self.right)
        self.source = probes @ self.left
        self.target = self.right @ d.T

    def table(self, f):
        return (self.left * f) @ self.right

    def score(self, f):
        return (self.source * f) @ self.target

    def error(self, source, ref):
        return np.sqrt(np.dot(self.distance2, np.square(source - ref)))

    def max_error(self, source, ref):
        """One absolute bound per query, common to every passage score."""
        a = np.abs(self.source * (source - ref))
        return a @ np.max(np.abs(self.target), axis=1)

    def verify(self, source, ref, k):
        score = self.score(source)
        if k < 1 or k >= score.shape[1]:
            raise ValueError("Need both a retained item and a challenger")
        rank = np.sort(score, axis=1)[:, ::-1]
        return rank[:, k - 1] - rank[:, k] > 2 * self.max_error(source, ref) + 1e-12
