"""Choose a single answer length from a nested book view before generating a word."""

from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

from .review_spend import allocate
from .review_value import expected, law

NAMES = ("last", "share", "mass", "uncertain", "outside", "blend", "head")


@dataclass(frozen=True)
class Forecast:
    cumulative: np.ndarray
    fractional: np.ndarray
    arrival: np.ndarray
    mass: np.ndarray
    strength: np.ndarray
    maximum: np.ndarray
    site: np.ndarray

    def values(self, name):
        c, r = self.cumulative, self.fractional
        if name == "last":
            return c
        if name == "share":
            return r
        if name == "mass":
            return self.mass
        if name == "uncertain":
            return (1 - c[:, :1]) * np.linspace(0, 1, c.shape[1])
        if name == "outside":
            return self.strength
        if name == "blend":
            return c + 0.5 * r
        if name == "head":
            return self.maximum
        raise ValueError("Unknown budget rule")


def predict(logits, counts, show, temperature=1.0):
    """The last piece arrives once, or never. Missing candidates remain in the denominator."""
    z, mask = np.asarray(logits, "d"), np.asarray(show)
    if (
        z.ndim != 2
        or mask.ndim != 3
        or (mask.shape[0], mask.shape[2]) != z.shape
        or mask.shape[1] < 2
        or mask.dtype != bool
        or not np.isfinite(z).all()
        or np.any(mask[:, :-1] & ~mask[:, 1:])
    ):
        raise ValueError("Check releases")
    d = law(z, counts, temperature)
    c, r = expected(d, mask)
    f = np.diff(c, axis=1, prepend=0.0, append=1.0)
    if f.min() < -1e-10 or np.diff(r, axis=1).min() < -1e-10:
        raise ArithmeticError("Unphysical arrival probability")
    mass = np.einsum("nk,nlk->nl", softmax(z, 1), mask)
    confidence = np.einsum("nk,nlk->nl", d.hit, mask)
    # Head score rewards views including the highest-scoring passage,
    # regardless of the probabilities for any combinations.
    peak = np.max(d.hit[:, None, :] * mask, axis=-1)
    return Forecast(c, r, np.maximum(0, f), mass, confidence, peak, d.hit)


def purchase(values, tokens, budget=None):
    """Hard cap on the full tokenized requests in a batch. Column one is the medium view."""
    x, w = np.asarray(values, "d"), np.asarray(tokens)
    if (
        x.ndim != 2
        or x.shape != w.shape
        or not 1 <= len(x) <= 32
        or x.shape[1] < 2
        or w.dtype.kind not in "iu"
        or w.min() < 1
        or w.max() > 16384
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid book batch")
    cap = int(w[:, 1].sum()) if budget is None else budget
    if not isinstance(cap, (int, np.integer)) or w.min(axis=1).sum() > cap:
        raise ValueError("Infeasible budget")
    return allocate(x, w, cap).choice


def capture(scores, n):
    """Exactly n expansions. Stable tie break by the original arrival order."""
    v = np.asarray(scores)
    if (
        v.ndim != 1
        or not np.isfinite(v).all()
        or not isinstance(n, (int, np.integer))
        or not 0 <= n <= len(v)
    ):
        raise ValueError("Invalid expansion set")
    a = np.zeros(len(v), bool)
    a[np.argsort(-v, kind="stable")[:n]] = True
    return a
