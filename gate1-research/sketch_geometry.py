"""Direct signed measurements of contextual states with decoded, document-specific axes."""

from dataclasses import dataclass

import numpy as np
from surface_map import conditional
from surface_public import embeddings


def sites(q, k):
    if q.ndim != 2 or q.shape[1] < 2 or not 1 <= k <= len(q) or not np.isfinite(q).all():
        raise ValueError("Invalid local probabilities")
    top = np.argsort(-q, axis=1, kind="stable")[:, :2]
    ranked = np.take_along_axis(q, top, axis=1)
    # Expected decrease of hard error if the two leaders can be separated.
    chosen = np.argsort(-ranked[:, 1], kind="stable")[:k]
    return chosen, top[chosen]


def transform(k, mode):
    if k <= 0 or k & (k - 1) or mode not in ("axis", "mixed"):
        raise ValueError("Invalid projection family")
    if mode == "axis":
        return np.eye(k, dtype="f8")
    mat = np.ones((1, 1))
    while len(mat) < k:
        mat = np.block([[mat, mat], [mat, -mat]])
    rng = np.random.Generator(np.random.PCG64(730911))
    flips = np.where(rng.bit_generator.random_raw(k) % 2, 1, -1)
    return (mat * flips[None, :]) / np.sqrt(k)


@dataclass
class Frame:
    positions: np.ndarray
    pair: np.ndarray
    center: np.ndarray
    axis: np.ndarray

    def coordinates(self, h):
        return np.einsum("nd,nd->n", h[self.positions] - self.center, self.axis, dtype="f8")


def conflicts(q, proposal, k):
    """Check contested labels first, using initial and one-pass confidence only."""
    if proposal.shape != q.shape or not np.isfinite(proposal).all():
        raise ValueError("Invalid competing scores")
    idx, pair = sites(q, len(q))
    local = q.argmax(1)
    next_best = proposal.argmax(1)
    clash = local != next_best
    distance = q - proposal
    a = np.arange(len(q))
    gain = distance[a, local] - distance[a, next_best]
    disputed = np.flatnonzero(clash)
    seq = disputed[np.argsort(-gain[disputed], kind="stable")]
    chosen = np.r_[seq, idx[~clash[idx]]][:k]
    if len(chosen) != k or not 1 <= k <= len(q):
        raise ValueError("Bad allocation")
    grid = np.empty_like(pair)
    grid[idx] = pair
    grid[seq, 1] = next_best[seq]
    return chosen, grid[chosen]


def frame(m, groups, q, k, proposal=None):
    chosen, pair = sites(q, k) if proposal is None else conflicts(q, proposal, k)
    v = embeddings(m)
    peak = np.take_along_axis(groups, q.argmax(1)[:, None], axis=1)[:, 0]
    options = np.repeat(peak[:, None], 2, axis=1)
    options[chosen] = groups[chosen[:, None], pair]
    if (options < 4).any():
        raise ValueError("Not a public direction")
    trial = conditional(m, v[peak], v[options])[chosen].astype("f8")
    center = trial.mean(axis=1)
    delta = trial[:, 1] - trial[:, 0]
    scale = (delta * delta).sum(1, keepdims=True)
    if np.min(scale) < 1e-8:
        raise ValueError("Duplicate local responses")
    return Frame(chosen, pair, center, 2.0 * delta / scale)


def direct(q, axes, matrix, signs, gain=4.0):
    """Fixed one-pass inverse of the projected signs, with pair mass conserved."""
    z = matrix.T @ signs
    rows = axes.positions[:, None]
    p = q[rows, axes.pair].astype("f8")
    mass = p.sum(1, keepdims=True)
    a = p * np.exp(np.stack([-z, z], axis=1) * gain / 2)
    if (mass <= 0).any():
        raise ValueError("Empty retained pair")
    result = q.copy()
    result[rows, axes.pair] = mass * a / a.sum(1, keepdims=True)
    return result
