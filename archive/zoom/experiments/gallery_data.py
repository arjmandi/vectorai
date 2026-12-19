"""Frozen input and purchase order for the linked display test."""

import numpy as np

from src.gallery import Gallery

from .volume_data import BASE
from .window_address import CAP, SCALE
from .window_books import TEST, inputs

FEES = (0, 8, 32, 128, 512)
RULES = ("price", "fill", "high", "short", "local", "current", "bridge")


def questions(smoke=False):
    for j in TEST:
        book = inputs(j)
        with np.load(BASE / "explanations" / f"signals-{j}.npz") as f:
            ids, mass = f["ids"], f["uses"]
        if not np.allclose(mass.sum(1), 1.0, atol=1.0e-10, rtol=0.0):
            raise ArithmeticError("Unexpected shares")
        for i, row in enumerate(mass):
            gain = np.rint(SCALE * row).astype(np.int64)
            if np.any(gain < 0):
                raise ValueError("Check prior predictions")
            yield j, i, Gallery.prepare(book.boundaries, ids[i], gain)
            if smoke and i == 5:
                return


def scale(smoke=False):
    m = 4096 if smoke else 1 << 20
    b = np.arange(m + 1, dtype=np.int64)
    ids = b[:-1]
    for code in range(4):
        if code == 0:
            w = np.ones(m, dtype=np.int64)
        elif code == 1:
            w = b[1:]
        elif code == 2:
            w = b[:0:-1].copy()
        else:
            w = np.random.default_rng(17299).integers(1, 1001, m)
        yield 44 + code, 0, Gallery(b, ids, w)


def limits():
    return CAP.astype(np.int64)
