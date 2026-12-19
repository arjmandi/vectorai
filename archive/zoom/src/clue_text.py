"""Static paragraph and 16-token means and contiguous question halves."""

from dataclasses import dataclass

import numpy as np

from .bekko import average
from .static_tables import normalize

LOCAL = 128
BLOCK = 16


def split(rows):
    for line in rows:
        k = len(line) // 2
        yield line[:k] if k else line
        yield line[k:]


def cells(line):
    return [line[j : j + BLOCK] for j in range(0, len(line), BLOCK)] or [[]]


def embed(model, rows, width):
    result = normalize(average(model.weights, rows, width))
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite projection")
    return result


def query(model, qs, width, local):
    rows = model.tokens(qs)
    q = embed(model, rows, width)
    parts = None
    if local:
        tilde = embed(model, list(split(rows)), LOCAL).reshape(len(q), 2, LOCAL)
        parts = np.concatenate((normalize(q[:, :LOCAL])[:, None], tilde), axis=1)
    return q, parts


@dataclass
class Sections:
    ptr: np.ndarray
    x: np.ndarray

    @classmethod
    def build(cls, model, rows):
        parts = [cells(s) for s in rows]
        ptr = np.r_[0, np.cumsum([len(v) for v in parts])].astype("i")
        return cls(ptr, embed(model, [v for p in parts for v in p], LOCAL))

    @classmethod
    def read(cls, p):
        with np.load(p) as f:
            return cls(f["ptr"], f["x"])

    def save(self, p):
        np.savez(p, ptr=self.ptr, x=self.x)
