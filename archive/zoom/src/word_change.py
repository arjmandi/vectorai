"""Sensitivities of a maximum ordered match to revealing any word or adjacent pair."""

import numpy as np

from .native import extension


def margins(groups, target, visible):
    active = np.asarray(visible)
    if (
        active.dtype != bool
        or active.ndim != 2
        or active.shape[1] != len(groups)
        or not active.size
    ):
        raise ValueError("Check visibility masks")
    ptr = np.r_[0, np.cumsum([len(x) for x in groups])]
    labels = {}

    def codes(words):
        return np.fromiter((labels.setdefault(w, len(labels)) for w in words), "i")

    x = codes(w for g in groups for w in g)
    return extension("word_change").margins(x, ptr.astype("i"), codes(target), active)


def prior(scores, lengths):
    # Simple relative rates from the older trained local model.
    x = np.asarray(scores, "d")
    c = np.asarray(lengths)
    if (
        x.ndim != 1
        or c.shape != x.shape
        or not x.size
        or not np.isfinite(x).all()
        or c.dtype.kind not in "ui"
        or np.any(c <= 0)
    ):
        raise ValueError("Check sentence scores and lengths")
    rel = (x - np.mean(x)) / max(0.001, np.std(x))
    return np.repeat(np.exp(np.clip(0.85 * rel, -3.0, 3.0)), c)


def exposure(rate, amount):
    w = np.asarray(rate, "d")
    target = np.asarray(amount, "d")
    if (
        w.ndim != 1
        or not w.size
        or target.ndim != 1
        or not target.size
        or not np.isfinite(w).all()
        or np.any(w <= 0)
        or not np.isfinite(target).all()
        or np.any(target < 0)
        or np.any(target > len(w))
    ):
        raise ValueError("Invalid reveal path")
    mean = np.minimum(target / len(w), 1.0 - 1.0e-15)
    low = np.zeros_like(mean)
    high = -np.log1p(-mean) / w.min()
    for _ in range(45):
        t = (low + high) * 0.5
        a = -np.expm1(-t[:, None] * w[None, :]).sum(1)
        low, high = np.where(a < target, t, low), np.where(a < target, high, t)
    t = (high + low) * 0.5
    return np.where((target >= len(w))[:, None], 1.0, -np.expm1(-t[:, None] * w[None, :]))


def draw(rate, cap, rng, n):
    if type(n) is not int or n < 1 or type(cap) is not int or cap < 1:
        raise ValueError("Check sample size or budget")
    count = len(rate)
    tau = (np.arange(n) + rng.random(n)) / n
    mixed = exposure(rate, np.minimum(count, (tau + 0.5) * cap))
    # Common uniforms pair the estimates, with independent sites and strata.
    noise = rng.random((n, count))
    return np.vstack([noise < tau[:, None], noise < mixed])


def labels(groups, target, rate, cap, rng, n=16):
    if len(rate) != len(groups):
        raise ValueError("Check word rates")
    active = draw(rate, cap, rng, n)
    scores, base = margins(groups, target, active)
    mu = scores.reshape(2, n, len(rate), 4).mean(axis=1)
    interactions = mu[:, :, 3].copy()
    lexicon = set(target)
    mu[:, :, 3] = [sum(token in lexicon for token in word) for word in groups]
    return np.moveaxis(mu, 0, 1), interactions, base.reshape(2, n).mean(axis=1)
