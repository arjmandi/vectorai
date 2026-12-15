"""Pointwise finite response tables from the local and relative-score readers.

The hypothetical context is fixed before a paid reply. Simulations never read the
actual response matrix. Every bin is possible, even for an unlikely observation.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit

from .conditional import Imputer, Teacher
from .reading_budget import log_wait
from .withhold import Signal


def replace_every(x, value):
    """Report the six statistics at each site when only that site is changed.

    A row contains m distinct one-position interventions, one per output site.
    Compute all m in O(m). Moments are defined here in binary64, then each
    statistic is rounded to binary32 before the tree tests.
    """
    x = np.asarray(x, "d")
    t = float(value)
    if x.ndim != 3 or not x.size or not np.isfinite(x).all() or not np.isfinite(t):
        raise ValueError("Invalid simulated reviewer input")
    d, q, m = x.shape
    out = np.empty((d, q, m, 6), "f")
    if m == 1:
        out.fill(0)
        out[..., 0] = t
        out[..., 4] = t
        return out
    # Delete one observation, then insert t. Work around cancellation near a constant.
    center = x.mean(2, keepdims=True)
    before = x - center
    without = center - before / (m - 1)
    mean = without + (t - without) / m
    old = (before**2).sum(2, keepdims=True) - before**2 * (m / (m - 1))
    variance = np.maximum(0.0, old / (m) + (t - without) ** 2 * ((m - 1) / (m * m)))
    top = np.amax(x, axis=2, keepdims=True)
    second = np.partition(x, -2, axis=2)[:, :, -2:-1]
    peak = np.maximum(t, np.where(x == top, second, top))
    scale = np.maximum(1e-6, np.sqrt(variance))
    # Stable ties count earlier equal observations but never the replaced position.
    above = x > t
    same = x == t
    rank = above.sum(2, keepdims=True) - above + np.cumsum(same, axis=2) - same
    out[..., 0] = t
    out[..., 1] = t - peak
    out[..., 2] = (t - mean) / scale
    out[..., 3] = rank
    out[..., 4] = mean
    out[..., 5] = (peak - mean) / scale
    return out


def intervene(teacher, law, mode="16"):
    if teacher.n != law.shape[0] or teacher.width != law.shape[1]:
        raise ValueError("Mismatched positions")
    total = np.zeros((*law.shape, len(law.levels)), "d")
    n = 0
    for draws in law.draws(mode):
        for k, r in enumerate(law.levels):
            z = replace_every(draws, r)
            y = teacher.respond(z.reshape(len(draws), -1, 6))
            total[:, :, k] += expit(y).sum(0).reshape(law.shape)
        n += len(draws)
    return total / n


def archive(net, teacher_model, design, features, prior):
    m = features.shape[1]
    sig = Signal(*net.channels(features, "feedback"))
    _, bayes = sig.expected(expit(prior))
    prob, _ = Signal(*net.channels(features, "observed")).expected(expit(prior))
    law = Imputer(prob, net.spec["medians"])
    stored = dict(
        probability=prob,
        base=expit(prior),
        bayes=bayes,
    )
    # The discriminative model has an absolute predicted logit. The Bayes
    # channel above instead normalizes its likelihood under negative replies.
    all_sites = np.ones(prior[:, :m].shape, bool)
    stored["local"] = np.stack(
        [
            expit(net.update(features, np.full(all_sites.shape, b, "f"), all_sites)).reshape(
                all_sites.shape
            )
            for b in law.levels
        ],
        axis=2,
    )
    teacher = Teacher(teacher_model, design, m)
    stored["tail"] = teacher.tail[:, m:].copy()
    for mode in ("mean", "16"):
        stored["teacher" + mode] = intervene(teacher, law, mode)
    for k, v in stored.items():
        if not np.isfinite(v).all() or (v < 0).any() or (v > 1).any():
            raise ArithmeticError(k)
    return stored


def logits(v):
    return logit(np.clip(v, 1.0e-12, 1.0 - 1.0e-12))


def law(data, name):
    if name in ("bayes", "local"):
        return data[name], data["base"][:, data["probability"].shape[1] :]
    if name in ("teachermean", "teacher16"):
        return data[name], data["tail"]
    if name not in ("blend", "plug", "balanced"):
        raise ValueError("Unknown observation law")
    other = "bayes" if name == "balanced" else "local"
    teacher = "teachermean" if name == "plug" else "teacher16"
    return tuple(0.5 * (a + b) for a, b in zip(law(data, other), law(data, teacher), strict=True))


@dataclass(frozen=True)
class Book:
    center: np.ndarray
    raw: np.ndarray
    tail: np.ndarray
    probability: np.ndarray

    @classmethod
    def from_table(cls, table, name):
        response, tail = law(table, name)
        weight = table["probability"]
        mu = logits(np.sum(response * weight, axis=2))
        return cls(mu, logits(response), logits(tail), weight)

    def options(self, radius):
        if radius < 0 or np.isnan(radius):
            raise ValueError("Invalid interval size")
        return np.clip(self.raw, self.center[:, :, None] - radius, self.center[:, :, None] + radius)

    def priorities(self, words, radius, temperature):
        if not 0 < temperature < 10 or words.shape != (
            len(self.center),
            self.center.shape[1] + self.tail.shape[1],
        ):
            raise ValueError("Invalid adjustment")
        offset = log_wait(words, 1024)
        prices = self.options(radius) / temperature - offset[:, : self.center.shape[1], None]
        common = self.tail / temperature - offset[:, self.center.shape[1] :]
        # Use the conditional expectation of the *bounded* score as the default forecast.
        mu = np.sum(prices * self.probability, axis=2)
        lower = prices.min(2)
        upper = prices.max(2)
        center = np.column_stack([np.clip(mu, lower, upper), common])
        return prices, center, np.column_stack([lower, common]), np.column_stack([upper, common])


def revealed(prices, base, bins):
    idx = np.asarray(bins)
    if (
        idx.shape != prices.shape[:2]
        or idx.dtype.kind not in "ui"
        or np.any(idx < 0)
        or np.any(idx >= prices.shape[2])
    ):
        raise ValueError("Check outcome codes")
    a = base.copy()
    a[:, : idx.shape[1]] = np.take_along_axis(prices, idx[:, :, None], axis=2)[:, :, 0]
    return a
