"""Portable inference for the conditional response distributions."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, softmax

from .opportunity import Distribution, design


def swish(x):
    return x * expit(x)


@dataclass
class Estimator:
    weights: dict

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as t:
            return cls(dict(t))

    def apply(self, batch):
        def linear(x, key):
            return x @ self.weights[key + ".weight"].T + self.weights[key + ".bias"]

        x, opened, window = batch
        z = swish(linear(x, "stem"))
        y = z + swish(linear(z, "mix"))
        p, q = linear(y, "first").transpose(2, 0, 1)
        p = p + 3.25 * x[..., 0] + 2.25 * x[..., 7]
        q = q + 1.35 + 1.5 * x[..., 8]
        p = np.where(opened, p, -1.0e4)
        scores = np.column_stack([p, np.zeros(len(p), "f")])
        r = swish(linear(y, "condition")[:, :, None] + linear(window, "width"))
        return scores, q, linear(r, "report")


def distribution(estimators, inputs, depth, starter="fit"):
    batch = design(inputs, depth)
    items = [t.apply(batch) for t in estimators]
    p, q, y = [np.mean(t, axis=0, dtype="d") for t in zip(*items, strict=True)]
    law = Distribution.from_logits(p, q, y)
    if starter != "fit":
        if starter not in ("prior", "raw", "half"):
            raise ValueError(starter)
        scores = inputs["prior"] + (0.0 if starter == "prior" else 2.0) * inputs["head"][:, :, 2]
        scores = np.where(batch[1], scores, -1.0e4)
        mass = softmax(scores, axis=1)
        if starter == "half":
            mass = (law.prior + mass) * 0.5
        law.prior = mass
    return law
