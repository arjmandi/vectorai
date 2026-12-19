"""Separable inference for a learned price. Each row accumulates terms in a fixed order."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit


@dataclass
class Net:
    kind: str
    center: np.ndarray
    spread: np.ndarray
    weights: tuple

    @classmethod
    def from_state(cls, kind, state):
        def read(k):
            return np.ascontiguousarray(state[k], dtype="d")

        return cls(
            kind,
            read("center"),
            read("spread"),
            tuple((read(f"score.{j}.weight"), read(f"score.{j}.bias")) for j in (0, 2, 4)),
        )

    def local(self, x):
        if x.ndim != 2 or x.shape[1] != len(self.center) or not np.isfinite(x).all():
            raise ValueError("Check input states")
        v = np.clip((x - self.center) / self.spread, -6, 6)
        for j, (w, b) in enumerate(self.weights):
            v = np.einsum("ij,kj->ik", v, w, optimize=False) + b
            if j < 2:
                v *= expit(v)
        return v[:, 0]

    def advance(self, x, previous=None):
        value = self.local(x)
        if previous is None:
            return value
        if self.kind.startswith("hazard"):
            return previous - np.logaddexp(0.0, value)
        return np.minimum(previous, value)

    def evaluate(self, x):
        y = np.empty(x.shape[:2], "d")
        last = None
        for j in range(x.shape[1]):
            last = self.advance(x[:, j], last)
            y[:, j] = expit(last)
        return y
