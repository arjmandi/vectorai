"""Portable coefficients of the book equation. No raw text or per-token activations."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .field import ROOT, exact_root, neural_root

SPANS = (64, 16, 4, 1)
D = 384


@lru_cache(maxsize=1)
def rotation():
    # 3 independent orthogonal Walsh blocks after a fixed signed permutation.
    rng = np.random.default_rng(42)
    h = np.array([[1]], np.float32)
    while len(h) < 128:
        h = np.block([[h, h], [h, -h]])
    return (
        np.kron(np.eye(3), h)[rng.permutation(D)] * rng.choice([-1, 1], (D, 1)) / np.sqrt(128)
    ).astype("f")


def pack(a):
    flat = (np.clip(np.rint(a * 48), -7, 7) + 7).astype(np.uint8)
    return flat[:, ::2] | (flat[:, 1::2] << 4)


def coefficients(code):
    x = np.stack((code & 15, code >> 4), axis=2).reshape(len(code), D)
    return (x.astype("f") - 7) / 48


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def chapter_groups(chapter, span):
    # Groups never cross chapter boundaries.
    groups = []
    for c in np.unique(chapter):
        ix = np.flatnonzero(chapter == c)
        groups.extend(ix[a : a + span] for a in range(0, len(ix), span))
    return groups


@dataclass
class Level:
    code: np.ndarray
    edges: np.ndarray
    anchors: np.ndarray
    first: np.ndarray
    end: np.ndarray
    chapter: np.ndarray

    def params(self, query):
        # Query in the shared basis. No reconstruction in the original encoder basis.
        s = unit(query) @ rotation() @ unit(coefficients(self.code)).T
        return s, self.bias(s)

    def bias(self, s):
        x = (s - s.mean(-1, keepdims=True)) / np.maximum(s.std(-1, keepdims=True), 1e-5)
        return np.clip(0.65 * x[..., self.edges], -2.5, 2.5).astype("f")

    def rank(self, query, model=None, r=33):
        s, b = self.params(query)
        z = exact_root(b) if model is None else neural_root(model, b, r)
        order = np.argsort(-z, axis=-1, kind="stable")
        return self.anchors[order], z

    def centre(self):
        return unit(unit(coefficients(self.code)).mean(0)) @ rotation().T

    def dump(self, path):
        np.savez(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            return cls(**dict(z))


def encode_level(hidden, chapter, span):
    groups = chapter_groups(chapter, span)
    first = np.array([a[0] for a in groups], np.uint32)
    end = np.array([a[-1] + 1 for a in groups], np.uint32)
    ch = chapter[first]
    avg = unit(np.array([hidden[a].mean(0) for a in groups]))
    # One value address per cell, fixed before seeing questions.
    anchors = np.array([a[np.argmax(hidden[a] @ avg[i])] for i, a in enumerate(groups)], np.uint32)
    code = pack(avg @ rotation())
    c = unit(coefficients(code))
    sim = c @ c.T
    i = np.arange(len(ch))
    left = np.where(ch == np.roll(ch, 1), np.maximum(i - 1, 0), i)
    right = np.where(ch == np.roll(ch, -1), np.minimum(i + 1, len(i) - 1), i)
    np.fill_diagonal(sim, -np.inf)
    linked = np.argmax(sim, axis=1)
    edges = np.stack((i, left, right, linked), 1).astype(np.uint32)
    return Level(code, edges, anchors, first, end, ch)


def levelpath(book, span):
    return ROOT / "output" / f"{book}-{span}.npz"


def get_level(book, span=1):
    return Level.load(levelpath(book, span))
