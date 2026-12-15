"""Separate ordering an answer from valuing information on groups of possible sources."""

from dataclasses import dataclass

import numpy as np

from .native import extension

METHODS = ("law", "forced", "margin", "tilt", "additive")
PRICES = (0, 1, 3, 7, 15, 31, 63)
BONUS = 0.25
SCALE = 2**16
EXPECTED = np.repeat([-3.0, 6.0, 10.5, 13.0, 15.2], 3)


def tags(m):
    """Both memberships are known for each address before any review."""
    late = np.arange(m.opening.shape[1]) >= 3
    hard = np.argsort(m.opening, axis=1) >= 3
    return late.astype(float) + hard.astype(float)


@dataclass
class Rewards:
    atom: np.ndarray
    initial: np.ndarray
    use: np.ndarray
    margin: np.ndarray | None
    forced: bool

    def moments(self, plan):
        return extension("offer_reward").moments(self.atom, self.initial, plan, self.forced)

    def serve(self, tasks, signals, reply=None):
        """Read only one bin and optional response per ordered verification. Mask unused entries."""
        n, k = self.initial.shape[:2]
        t = np.asarray(tasks)
        code = np.asarray(signals)
        if (
            t.shape != (n, k)
            or t.dtype.kind not in "iu"
            or t.min() < 0
            or t.max() > self.atom.shape[2]
            or code.shape != t.shape
            or code.dtype.kind not in "iu"
        ):
            raise ValueError("Check purchased measurements")
        i, j = np.nonzero(t)
        w = t[i, j] - 1
        z = code[i, j]
        if (z < 0).any() or (z >= self.atom.shape[3]).any():
            raise ValueError("Missing signal")
        rank = self.initial[:, :, 0].copy()
        if self.forced:
            rank[t.any(1)] = -np.inf
        rank[i, j] = self.atom[i, j, w, z, 0]
        if self.margin is not None and reply is not None:
            v = np.asarray(reply)[i, j]
            if v.ndim != 2 or v.shape[1] < 4 or not np.isfinite(v[:, 2:4]).all():
                raise ValueError("Missing returned strength")
            rank[i, j] = self.margin[i, j] + 1.5 * (v[:, 2] - 0.5 * v[:, 3])
        accepted = np.zeros_like(t)
        accepted[i, j] = np.where(self.use[i, j, w, z], w + 1, 0)
        winner = rank.argmax(1)
        return winner, accepted[np.arange(n), winner]

    def replay(self, tasks, bins, replies=None):
        codes = np.full(tasks.shape, -1, "i")
        i, j = np.nonzero(tasks)
        paid = i, j, tasks[i, j] - 1
        codes[i, j] = bins[paid]
        obs = None
        if self.margin is not None and replies is not None:
            obs = np.full(tasks.shape + (4,), np.nan)
            obs[i, j] = replies[paid][:, :4]
        return self.serve(tasks, codes, obs)


def pricing(a, m, law, method, eta=0):
    if method not in METHODS or not (np.isfinite(eta) and eta >= 0.0):
        raise ValueError("Invalid rule")
    forced = method in ("margin", "forced")
    p = law.prior
    rank, score = law.prices(BONUS, forced)
    term = None
    if method == "tilt":
        factor = 1 + eta * tags(m)
        rank *= factor
        score *= factor[:, :, None, None]
    if method == "margin":
        term = a["prior"] + 2 * a["head"][:, :, 2]
        rank = term + 0.15 * a["head"][:, :, 3]
        score = np.broadcast_to(term[:, :, None, None] + 1.5 * EXPECTED, score.shape)
    initial = np.stack([rank, p * law.cheap, p], -1)
    use = (law.revised >= law.original) | forced
    quality = np.where(use, law.revised, law.original)
    pi = p[:, :, None, None]
    atom = np.stack([score, law.null, pi * quality, pi * law.positive], -1)
    return Rewards(atom, initial, use, term, forced)


def components(m, moments):
    """Cost-independent rewards. Last axes are group, then quality or source."""
    sums = moments.sum(2)
    extra = np.einsum("ni,nmij->nmj", tags(m), moments)
    return np.stack((sums, extra), axis=-2)


def bid(m, forecast, method, weight, eta):
    if method not in METHODS or not (
        np.isfinite(weight) and weight >= 0 and np.isfinite(eta) and eta >= 0
    ):
        raise ValueError("Check reward")
    mix = forecast[:, :, 0] + eta * forecast[:, :, 1]
    u = mix[:, :, 0] + weight * mix[:, :, 1]
    if method == "additive":
        u = m.additive(u)
    price = np.rint((u - u[:, :1]) * SCALE)
    if not np.isfinite(price).all() or abs(price).max() > 2**25:
        raise ValueError("Budget solver precision exceeded")
    return price.astype("i")
