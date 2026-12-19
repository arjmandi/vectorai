"""Allocate prefixes of book reviews knowing their costs and only the static scores."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, softmax

from .edition_review import BINS, DEPTHS, coverage_gain
from .review_spend import allocate

CHUNK = 32
NAMES = (
    *[f"law{x}" for x in BINS],
    "count",
    "patience",
    "uncertain",
    "shared",
    "direct",
    "combine",
)


def descriptors(s):
    z, w = s.ordered()
    norm = softmax(z, axis=1)
    pairs = []
    for a in (z, expit(z), norm, np.log(w)):
        u = a[:, :64]
        pairs.extend(
            (
                u[:, :6],
                u[:, [7, 11, 15, 23, 31, 47, 63]],
                np.mean(u, 1, keepdims=True),
                np.std(u, 1, keepdims=True),
            )
        )
    z = expit(z)
    pairs.extend(
        (
            coverage_gain(s),
            z.cumsum(1)[:, [3, 7, 15, 31, 63, 255, 511]],
            s.fees.astype("d") / 1000.0,
            -(norm * np.log(np.maximum(norm, 1.0e-100))).sum(1, keepdims=True),
        )
    )
    return np.column_stack(pairs)


@dataclass
class Direct:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    gain: np.ndarray

    @classmethod
    def fit(cls, x, g):
        mu = x.mean(0)
        scale = x.std(0).clip(min=1.0e-7)
        b = ((x - mu) / scale).clip(-5.0, 5.0)
        reward = g.mean(0)
        w = np.linalg.solve(b.T @ b + 2.0 * len(b) * np.eye(b.shape[1]), b.T @ (g - reward))
        return cls(mu, scale, w, reward)

    def estimate(self, x):
        return ((x - self.mean) / self.scale).clip(-5.0, 5.0) @ self.weights + self.gain

    def dump(self, path):
        np.savez(path, mean=self.mean, scale=self.scale, weights=self.weights, gain=self.gain)

    @classmethod
    def load(cls, path):
        with np.load(path) as d:
            return cls(**dict(d))


def predictions(s, law, direct, names=NAMES):
    if not set(names).issubset(NAMES):
        raise ValueError("Check buyer")
    scores = {}
    for size in BINS:
        tag = f"law{size}"
        if tag in names or size == 16 and {"count", "patience", "combine"}.intersection(names):
            value = law.gain(s, size)
            v = value - value[:, :1]
            scores[tag] = v.mean(2)
            if size == 16:
                scores["count"] = v[:, :, :2].mean(2)
                scores["patience"] = v[:, :, 2]
    if "uncertain" in names:
        scores["uncertain"] = coverage_gain(s)
    if "shared" in names:
        scores["shared"] = np.broadcast_to(direct.gain, s.tokens.shape[:1] + direct.gain.shape)
    if "direct" in names or "combine" in names:
        scores["direct"] = direct.estimate(descriptors(s))
    if "combine" in names:
        scores["combine"] = 0.5 * (scores["direct"] + scores["law16"])
    return {key: scores[key] for key in names}


def purchases(s, values, anchor):
    v = np.asarray(values, "d")
    c = s.fees
    if not np.isin(anchor, DEPTHS[1:7]) or v.shape != c.shape or not np.isfinite(v).all():
        raise ValueError("Invalid budget or scores")
    idx = int(np.flatnonzero(DEPTHS == anchor)[0])
    out = np.zeros(len(v), "i")
    blocks = []
    for j in range(0, len(v), CHUNK):
        f = slice(j, j + CHUNK)
        cap = int(c[f, idx].sum())
        trade = allocate(v[f], c[f], cap)
        out[f] = DEPTHS[trade.choice]
        blocks.append(
            dict(
                start=j,
                questions=len(v[f]),
                cap=cap,
                bill=trade.cost[-1],
                steps=trade.examined,
                peak=trade.peak,
                states=trade.states,
                score=trade.gain[-1],
            )
        )
    return out, blocks
