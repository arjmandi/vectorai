"""Condition a second purchase on only the first authorized observations."""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp, softmax

from .allowance import SCALE, choose
from .scan_budget import passages


def facts(prior, length, head, start, rich):
    """Likelihood increments relative to an outside state that is always present."""
    p = np.asarray(prior, "d")
    n, k = p.shape
    if (
        k != 8
        or type(start) is not int
        or start not in (1, 2, 3)
        or head.shape != (n, 8, 6)
        or not np.isfinite(head[:, :start]).all()
        or length.shape != p.shape
        or length.min() <= 0
    ):
        raise ValueError("Check authorized facts")
    lo, hi, peak, confidence, gap, center = head[:, :start].astype("d").transpose(2, 0, 1)
    if np.any((lo < 0) | (hi <= lo) | (hi > length[:, :start])):
        raise ValueError("Invalid visible location")
    prop = p[:, :start]
    active = prop + 2 * peak
    score = active + 0.15 * confidence
    initial = np.zeros_like(p)
    initial[:, :start] = 1.0
    seen = np.stack(
        np.broadcast_arrays(
            1.0,
            peak / 2.0,
            confidence / 4.0,
            center / 3.0,
            gap / 2.0,
            np.log1p(hi - lo),
            lo == 0,
            hi == length[:, :start],
            np.maximum(peak, 0.0),
            np.minimum(confidence + 3.0, 0.0) / 3.0,
            (prop / 4.0) * (peak / 3.0),
            np.tanh((confidence + 1.0) / 3.0),
            np.log(length[:, :start] / 144.0),
        ),
        2,
    )
    x = np.zeros((n, 8, seen.shape[2]))
    x[:, :start] = seen
    if not rich:
        return x
    # Public aggregate visible to both seen and unseen candidates.
    b = score.max(1, keepdims=True)
    pos = score.argmax(1)
    ix = np.arange(n)
    largest = confidence[ix, pos, None]
    s = peak[ix, pos, None]
    rel = p - p[:, :1]
    rank = np.broadcast_to(np.arange(8), p.shape)
    more = [
        b / 4,
        s / 3,
        largest / 5,
        logsumexp(active, axis=1, keepdims=True) / 4,
        np.tanh(s / 2.0),
        np.tanh(largest / 3.0),
        s * rel / 12.0,
        largest * rel / 18.0,
        (1 - initial) * s / 2.0,
        (1 - initial) * largest / 4.0,
        (rank >= 3) * s / 2.0,
        (rank >= 3) * largest / 4.0,
        (rank == 0) * s / 2.0,
        (rank == 0) * largest / 4.0,
        np.maximum(0.0, b - p) / 6.0,
        np.minimum(0.0, b - p) / 6.0,
    ]
    return np.concatenate([x, np.stack([np.broadcast_to(z, p.shape) for z in more], 2)], 2)


def flow(base, change, steps=0):
    """Normalize once after integrating the linearly shifted, unnormalized evidence."""
    p, z = np.asarray(base, "d"), np.asarray(change, "d")
    if (
        p.ndim != 2
        or p.shape != z.shape
        or p.shape[1] != 9
        or not np.isfinite(p).all()
        or not np.isfinite(z).all()
        or type(steps) is not int
        or steps < 0
    ):
        raise ValueError("Check log likelihoods and mesh")
    if steps == 0:
        return softmax(p + z, axis=1)
    d = z - z.max(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        step = np.where(d > -steps, steps * np.log1p(d / steps), -np.inf)
    return softmax(p + step, axis=1)


@dataclass(frozen=True)
class Resume:
    start: int
    model: str
    amount: float
    unit: str = "locations"
    late: int = 1
    steps: int = 0

    def __post_init__(self):
        if (
            type(self.start) is not int
            or self.start not in (1, 2, 3)
            or self.model not in ("prior", "local", "rich", "gap", "peak", "uniform")
            or not self.start <= self.amount <= 8
            or self.late not in (1, 2, 4, 8)
            or self.unit not in ("tokens", "locations")
            or self.model in ("gap", "peak", "uniform")
            and (self.unit != "locations" or self.late != 1)
            or type(self.steps) is not int
            or self.steps < 0
        ):
            raise ValueError("Invalid second observation plan")

    def predictions(self, p, d, q, h, model):
        if self.model in ("gap", "peak", "uniform"):
            raw = h[:, : self.start]
            if not np.isfinite(raw).all():
                raise ValueError("Missing pilot forecasts")
            terms = p[:, : self.start] + 2 * raw[:, :, 2]
            if self.model == "uniform":
                return np.zeros(len(p))
            if self.model == "peak":
                return (terms + 0.15 * raw[:, :, 3]).max(1)
            u = p.copy()
            u[:, : self.start] = terms
            u[:, self.start :] -= 3.2
            top = np.sort(u, 1)[:, -2:]
            return top[:, 1] - top[:, 0]
        base = passages(p, d, q) @ model["coef"]
        null = np.zeros(len(p))
        if self.model == "prior":
            delta = np.zeros_like(base)
        else:
            features = facts(p, d, h, self.start, self.model == "rich")
            delta = features @ model[f"{self.model}_{self.start}"]
        return flow(np.column_stack([base, null]), np.column_stack([delta, null]), self.steps)

    def allocate(self, d, weights):
        n = len(d)
        j = self.start
        money = int(n * (self.amount - j) * (160 if self.unit == "tokens" else 1) + 1.0e-9)
        if self.model in ("uniform", "gap", "peak"):
            order = np.argsort(weights, kind="stable")
            if self.model == "uniform":
                depth = np.full(n, j + money // n, "i")
                depth[: money % n] += 1
            else:
                depth = np.full(n, j, "i")
                depth[order] = j + np.clip(money - (8 - j) * np.arange(n), 0, 8 - j)
            return depth
        if weights.shape != (n, 9) or (weights < 0).any() or not np.allclose(weights.sum(1), 1.0):
            raise ValueError("Invalid posterior")
        rates = np.where(np.arange(8) >= 3, self.late, 1)
        value = np.column_stack([np.zeros(n), (weights[:, j:8] * rates[j:]).cumsum(1)])
        v = np.rint(value * SCALE).astype("i")
        if self.unit == "tokens":
            cost = np.column_stack([np.zeros(n, "i"), d[:, j:].cumsum(1)])
        else:
            cost = np.broadcast_to(np.arange(v.shape[1]), v.shape)
        picked = choose(v, cost, money)
        return (picked.actions + j).astype("i")

    def get(self, p, d, q, h, model):
        return self.allocate(d, self.predictions(p, d, q, h, model))
