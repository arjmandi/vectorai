"""Integrated logit change and controls sharing exactly the same design."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve


def centered(scores):
    x = np.asarray(scores, float)
    if x.ndim < 1 or x.shape[-1] != 4 or not np.isfinite(x).all():
        raise ValueError("Four valid logits required")
    return x - x.mean(axis=-1, keepdims=True)


def margin(x):
    y = np.sort(centered(x), axis=-1)
    return y[..., -1] - y[..., -2]


def blocks(states, outputs, design):
    # States are already normalized. Last and lagged refer to the current stop.
    last, lagged = states
    v = tuple(np.asarray(t, float) for t in (last, lagged))
    if v[0].ndim != 2 or v[0].shape != v[1].shape or min(v[0].shape) < 1:
        raise ValueError("Invalid pair of observed states")
    if design == "state":
        return v[:1]
    if design == "pair":
        return v
    if design == "change":
        return (v[0], v[0] - v[1])
    if design == "logits":
        s = centered(outputs)
        if s.ndim != 3 or len(s) != len(last):
            raise ValueError("Expected historical readouts")
        return (s.reshape(len(s), -1),)
    raise ValueError("Unknown stopping features")


@dataclass(frozen=True)
class Probe:
    design: str
    shift: bool
    weight: tuple
    intercept: np.ndarray

    @property
    def elements(self):
        return sum(a.size for a in self.weight) + self.intercept.size

    def predict(self, states, outputs):
        features = blocks(states, outputs, self.design)
        x = sum((z @ a for z, a in zip(features, self.weight, strict=True)), self.intercept)
        return centered(x) + centered(outputs[:, -1]) if self.shift else centered(x)


@dataclass
class Fit:
    design: str
    stop: int
    blocks: tuple
    kernel: np.ndarray

    @classmethod
    def prepare(cls, states, observed, design):
        x = blocks(states, observed, design)
        if (
            len(observed) != len(x[0])
            or observed.ndim != 3
            or observed.shape[1] < 1
            or observed.shape[2] != 4
        ):
            raise ValueError("Missing or future logits")
        info = []
        gram = 0.0
        for m in x:
            if not np.isfinite(m).all():
                raise ValueError("Nonfinite training inputs")
            mu = m.mean(axis=0)
            z = m - mu
            inv = 1.0 / max(1e-12, float((z * z).sum(1).mean() * len(x)))
            gram = gram + (z @ z.T) * inv
            info.append((z, mu, inv))
        return cls(design, observed.shape[1], tuple(info), gram)

    def estimate(self, y, penalty):
        if not 0 < penalty < np.inf:
            raise ValueError("Use positive ridge penalty")
        m = y.mean(0)
        reg = self.kernel + penalty * np.eye(len(self.kernel))
        dual = solve(reg, y - m, assume_a="pos")
        weights = []
        for z, mu, inv in self.blocks:
            w = (z.T @ dual) * inv
            weights.append(w)
            m = m - mu @ w
        return weights, m

    def train(self, logits, penalty, shift=True, steps=False):
        z = centered(logits)
        if z.ndim != 3 or len(z) != len(self.kernel) or z.shape[1] <= self.stop:
            raise ValueError("Need a completed trajectory")
        if steps and not shift:
            raise ValueError("Increment path needs a starting value")
        if steps:
            delta = np.diff(z[:, self.stop - 1 :], axis=1)
            w, b = self.estimate(delta.reshape(len(z), -1), penalty)
            b = b.reshape(-1, 4).sum(0)
            w = [a.reshape(a.shape[0], -1, 4).sum(1) for a in w]
        else:
            target = z[:, -1] - z[:, self.stop - 1] if shift else z[:, -1]
            w, b = self.estimate(target, penalty)
        return Probe(self.design, shift, tuple(w), b)


def fold(probe: Probe):
    """Compile the change estimate into coefficients of the observed pair."""
    if probe.design != "change":
        return probe
    first, delta = probe.weight
    return Probe("pair", probe.shift, (first + delta, -delta), probe.intercept)
