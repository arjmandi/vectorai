"""Matched controls for the question-specific support field."""

import numpy as np
from scipy.special import expit, softmax

from .motif_walk import gradient, visibility

SCOPES = ("plain", "words", "first", "steps", "flow")
GOALS = ("each", "large", "finish")
AXES = {"first": [0], "steps": [0, 3, 4], "flow": [0, 1, 2]}


def labels(hit, k, logits):
    """Three distinct payoffs computed at a known set of training addresses.

    A required position outside the retained candidates is assigned zero
    visibility. This makes the all-address contribution vanish, as required.
    """
    if hit.dtype != bool or k.shape != (len(hit),) or hit.shape != logits.shape:
        raise ValueError("Check input arrays")
    n, m = hit.shape
    if (k < 1).any() or (k > 4).any() or (hit.sum(1) > k).any() or m <= 64:
        raise ValueError("Invalid source counts or shortlist")
    rank = np.argsort(np.argsort(-logits, axis=1, kind="stable"), axis=1)
    ok = hit.sum(1) == k
    p = visibility(m, 32, 0.5)[rank]
    response = gradient(hit, p) * ok[:, None]
    reward = 0.1 * hit + 0.9 * response
    cost = np.asarray([0.06, 0.12, 0.30, 1])[k - 1]
    return {
        "each": (hit.astype("f"), np.ones(n, "f")),
        "large": (hit.astype("f"), cost.astype("f")),
        "finish": (reward.astype("f"), cost.astype("f")),
    }


def term_mass(logits, match):
    if (
        logits.shape != match.shape[:2]
        or logits.ndim != 2
        or not np.isfinite(logits).all()
        or match.ndim != 3
    ):
        raise ValueError("Invalid word association scores")
    return (logits[:, None, :] @ match).squeeze(1)


def basic(prior, words):
    z = np.asarray(prior)
    p = expit(z)
    rank = np.argsort(np.argsort(-z, axis=1, kind="stable"), axis=1)
    s = np.take_along_axis(
        z, np.argsort(-z, axis=1, kind="stable")[:, [0, 1, 3, 7, 15, 31, 63, 255]], axis=1
    )
    col = [z, rank, np.log1p(words)]
    for v in (p.sum(1), p.max(1), np.square(p).sum(1), z.std(1)):
        col.append(np.broadcast_to(v[:, None], z.shape))
    for k in range(s.shape[1]):
        col.append(z - s[:, k, None])
    return np.stack(col, axis=-1).astype("f")


def recurrence(prior, match, df, f):
    """A direct model sees the same clue probabilities and term incidence."""
    shape = prior.shape
    out = []

    def field(a):
        if a.ndim == 1:
            a = a[:, None]
        out.append(np.broadcast_to(a, shape))

    for v in f["count"].T:
        field(v)
    p = expit(prior)
    q = np.maximum(p.sum(1, keepdims=True), 1.0e-10)
    exposure = (match @ p[..., None]).squeeze(2) / q
    den = np.maximum(df, 1)
    for head in ("common", "related"):
        x = f[head]
        a = np.argsort(-x, axis=1, kind="stable")
        for r in range(3):
            loc = (np.arange(len(x)), a[:, r])
            m = match[loc]
            val = x[loc]
            field(val)
            field(m)
            field(m * val[:, None])
            if r == 0:
                field(den[loc])
                field(exposure[loc])
        for weight in (expit(x), softmax(x, axis=1), softmax(x - np.log(den), axis=1)):
            field(term_mass(weight, match))
            field(term_mass(weight / np.sqrt(den), match))
            field(term_mass(weight / np.maximum(exposure, 0.02), match))
            field(term_mass(weight / np.maximum(match.sum(-1), 1), match))
        y = np.take_along_axis(x, a[:, :16], axis=1)
        m1 = np.take_along_axis(match, a[:, :16, None], axis=1)
        field(np.max(np.where(m1, y[..., None], -40.0), axis=1))
    return np.stack(out, axis=-1).astype("f")


def diffusion(prior, states, axes):
    if states.shape != (*prior.shape, 6, 3, 4) or not np.isfinite(states).all():
        raise ValueError("Invalid trajectory")
    x = states[:, :, axes].reshape(*prior.shape, -1)
    seed = states[:, :, 5, :, 0]
    p = expit(prior)
    q = p / np.maximum(1e-12, p.sum(1, keepdims=True))
    return np.concatenate([seed, x, x / (q[..., None] + 1.0e-8)], axis=2).astype("f")


def representation(prior, words, match, df, f, states, mode):
    if mode not in SCOPES:
        raise ValueError("Unknown observation set")
    chunks = [basic(prior, words)]
    if mode != "plain":
        chunks.append(recurrence(prior, match, df, f))
    if mode in AXES:
        chunks.append(diffusion(prior, states, AXES[mode]))
    return np.concatenate(chunks, axis=-1)


def simple(prior, match, df, f):
    for head in ("common", "related"):
        z = f[head].astype("d") - np.log(df)
        a = term_mass(softmax(z, axis=1), match)
        yield head + "_mass", prior + 2 * a
        yield head + "_log", prior + 0.3 * np.log(0.005 + a)
