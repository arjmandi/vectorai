"""Conditional inspection of up to eight competing passages. Expose scores through a callback."""

from dataclasses import dataclass

import numpy as np

from .native import extension
from .opportunity import design


def variables(a):
    x, visible, window = design(a, 8)
    if not visible.all():
        raise ValueError("This first controller already requested eight cheap estimates")
    base = np.broadcast_to(x[:, :, None], (*window.shape[:-1], x.shape[-1]))
    return np.concatenate([base, window], -1)


def outcome(a, full):
    z = full[..., 2].astype("d") - 0.5 * full[..., 3]
    left, right = a["starts"][..., None], a["ends"][..., None]
    exact = (left == full[..., 0]) & (right == full[..., 1])
    overlap = (left < full[..., 1]) & (right > full[..., 0])
    state = np.searchsorted(np.linspace(-18.0, 18.0, 17)[1:-1], z, side="right")
    category = state * 3 + exact.astype(int) + overlap.astype(int)
    return category, z


@dataclass
class Discrete:
    scores: np.ndarray
    weights: np.ndarray
    marks: np.ndarray

    def choose(self, fee, seen, kind="optimal"):
        return extension("contest").decide(
            self.scores,
            self.weights,
            self.marks,
            fee,
            seen,
            {"optimal": 2, "one": 1, "stop": 0}[kind],
        )

    def take(self, i):
        return Discrete(self.scores[i], self.weights[i], self.marks[i])


def group(score, prob, base, bins=16, partial=0.0):
    """Shrink the learned score distribution, preserving total agreement mass."""
    if bins not in (1, 2, 4, 8, 16) or not 0 <= partial <= 1 or len(score) != 16:
        raise ValueError("Check number of scoring bins or reward")
    q = np.asarray(prob, "d")
    n, m = base.shape
    if q.shape != (n, m, 16, 3) or np.any(q < 0) or not np.isfinite(q).all():
        raise ValueError("Check joint probabilities")
    p = q.sum(3)
    mass = p.reshape(n, m, bins, -1).sum(-1)
    w = (p * score).reshape(n, m, bins, -1).sum(-1)
    centers = np.divide(w, mass, out=np.zeros_like(w), where=mass > 0)
    marks = (q[..., 2] + partial * q[..., 1]).reshape(n, m, bins, -1).sum(-1)
    return Discrete(base[:, :, None] + 1.5 * centers, mass, marks)


@dataclass
class Decision:
    positions: np.ndarray
    opened: np.ndarray
    traces: list
    prediction: np.ndarray
    steps: np.ndarray


def visit(law, price, get, kind="optimal"):
    """Request a score only after its decision. Re-evaluate the agenda after each purchase."""
    n, m = law.scores.shape[:2]
    if price.shape != (n, m):
        raise ValueError("Wrong number of prices")
    left = np.arange(n)
    out = np.full(n, -1, "i")
    seen = np.full((n, m), np.nan)
    history = []
    estimate = np.full((n, 2), np.nan)
    step = np.zeros((n, m), "i")
    while len(left):
        act, cost, _, _ = law.take(left).choose(price[left], seen[left], kind)
        if not history:
            estimate[:] = cost
        stop = act[:, 1] < 0
        out[left[stop]] = act[stop, 0]
        if stop.all():
            break
        left = left[~stop]
        k = act[~stop, 1]
        assert not np.isfinite(seen[left, k]).any()
        x = np.asarray(get(left, k))
        if x.shape != left.shape or not np.isfinite(x).all():
            raise ValueError("Missing or repeated answer")
        seen[left, k] = x
        history.append(len(x))
        step[left, k] = len(history)
    opened = np.isfinite(seen)
    assert (out >= 0).all() and opened.sum() == sum(history) and len(history) <= m
    return Decision(out, opened, history, estimate, step)
