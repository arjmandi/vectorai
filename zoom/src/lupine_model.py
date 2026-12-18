"""Shared linear potentials for whole sets. No references are needed to score new pages."""

from dataclasses import dataclass

import numpy as np

from .guten import check
from .lupine import Space
from .lupine_inputs import COUNT, COUNT_LOCAL, LOCAL, NAMES, START
from .mulberry import SIZE
from .native import extension

METHODS = ("direct", "single", "revised")
D = len(NAMES)
H = len(COUNT)
WIDTH = D + SIZE * H


def restrictions(mode):
    check(mode in METHODS)
    z = np.r_[np.full(D, 1.4), np.full(SIZE * H, 2.8)]
    if mode == "direct":
        z[LOCAL:D] = 0.0
        z[D:].reshape(SIZE, H)[:, COUNT_LOCAL:] = 0.0
    if mode == "single":
        z[D + H :] = 0.0
    return z


@dataclass
class Batch:
    area: Space
    prior: np.ndarray
    x: np.ndarray
    h: np.ndarray

    @classmethod
    def make(cls, samples):
        return cls(
            Space.make([s.layout for s in samples]),
            np.concatenate([s.prior for s in samples]),
            np.concatenate([s.x for s in samples]),
            np.stack([s.h for s in samples]).astype(float) / 127.0,
        )

    def raw(self, beta):
        check(beta.shape == (WIDTH,))
        z = extension("lupine_model").score(self.x, self.prior, beta[:D])
        b = np.broadcast_to(START, (len(self.h), SIZE + 1)).copy()
        b[:, 1:] += self.h @ beta[D:].reshape(SIZE, H).T
        return z, b

    def backward(self, g, c):
        return np.r_[extension("lupine_model").backward(self.x, g), (c[:, 1:].T @ self.h).ravel()]

    def predict(self, beta, single=False, decode=True):
        return self.area.solve(*self.raw(beta), single=single, decode=decode)
