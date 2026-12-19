"""Conditional probabilities of a normalized answer in each interval-count class."""

from dataclasses import dataclass

import numpy as np

from .membership import prices
from .native import extension


@dataclass
class Panel:
    spans: np.ndarray
    conditional: np.ndarray
    logz: np.ndarray
    minimum: float
    bound: float
    cutoff: float
    work: dict

    def mixture(self, logits=None, trust=0.0, temperature=1.0, null=1.0):
        """Geometric pooling on feasible classes only."""
        if not (0 <= trust <= 1 and 0 < temperature < np.inf and 0 < null < np.inf):
            raise ValueError("Check count settings")
        use = np.isfinite(self.logz)
        v = self.logz[use].copy()
        if trust:
            if logits is None:
                raise ValueError("Missing classifier")
            head = np.asarray(logits, float)
            if head.shape != (4,) or not np.isfinite(head).all():
                raise ValueError("Invalid classifier")
            v = (1 - trust) * v + trust * head[use] / temperature
        v[0] += np.log(null)
        u = np.zeros(4)
        scores = np.exp(v - np.max(v))
        u[use] = scores / scores.sum()
        return u

    def probabilities(self, weights):
        w = np.asarray(weights, float)
        if (
            w.shape != (4,)
            or not np.all((w >= 0) & (w <= 1))
            or abs(w.sum() - 1) > 1e-12
            or np.any(w[~np.isfinite(self.logz)] != 0)
        ):
            raise ValueError("Need a distribution on feasible counts")
        p = self.conditional @ w
        if not np.all((p >= 0) & (p <= 1 + 1e-12)):
            raise ArithmeticError("Invalid membership")
        return np.minimum(p, 1.0), float(w[0])

    def plan(self, weights):
        return prices(*self.probabilities(weights), self.minimum)

    def select(self, weights, price):
        return self.spans[self.plan(weights).choose(price)]


def solve(scores, tokens, minimum=0.1, dense=False):
    a, b = tokens
    if a.dtype != np.int32 or b.dtype != np.int32:
        raise ValueError("Token ids must be int32")
    data = extension("census").table(
        np.ascontiguousarray(scores, "d"),
        np.ascontiguousarray(a),
        np.ascontiguousarray(b),
        minimum,
        dense,
    )
    return Panel(
        data.pop("spans"),
        data.pop("conditional"),
        data.pop("logz"),
        minimum,
        data.pop("bound"),
        data.pop("cutoff"),
        data,
    )
