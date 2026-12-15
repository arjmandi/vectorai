"""Separate the response of an offered string from the string's source locations."""

from dataclasses import dataclass

import numpy as np

from .window_flow import engine, ids


def intervals(h, d):
    """Entry (i,j) with i <= j gives the credit for i through j inclusive."""
    h = np.asarray(h)
    d = np.asarray(d)
    if d.shape != (*h.shape, h.shape[-1]):
        raise ValueError("Check piece axes")
    # Row i, col j is h_j minus points already earned between i and j-1.
    marginal = h[..., None, :] - d[..., ::-1, :].cumsum(-2)[..., ::-1, :]
    return np.triu(marginal).cumsum(-1)


@dataclass
class Pieces:
    lengths: np.ndarray
    h: np.ndarray
    d: np.ndarray

    @classmethod
    def from_terms(cls, x, y, lengths):
        """Compact exact match derivatives. Piece boundaries are given in scoring tokens."""
        widths = ids(lengths)
        if widths.min(initial=0) < 0 or not len(widths) or widths.sum() != len(x):
            raise ValueError("Expected a complete partition of one sequence")
        k = len(widths)
        # Native events are one-based. -1 marks an initial occurrence.
        event = engine().scan(ids(x), ids(y), False)
        part = np.repeat(np.arange(k), widths)
        part = np.r_[-1, part]
        target, origin = part[event].T
        cross = origin != target
        h = np.bincount(target[cross], minlength=k)
        linked = cross & (origin >= 0)
        edge = origin[linked] * k + target[linked]
        d = np.bincount(edge, minlength=k * k).reshape(k, k)
        return cls(widths, h, d)

    @classmethod
    def strings(cls, sequence, target):
        index = {}
        x = [index.setdefault(v, len(index)) for piece in sequence for v in piece]
        y = [index.get(v, -1) for v in target]
        return cls.from_terms(x, y, list(map(len, sequence)))

    def __post_init__(self):
        n, h, d = self.lengths, self.h, self.d
        if n.ndim != 1 or h.shape != n.shape or d.shape != (len(h), len(h)) or not len(n):
            raise ValueError("Check possible pieces")
        if not all(np.isfinite(v).all() for v in (n, h, d)):
            raise ValueError("Nonfinite credit")
        if (
            min(n) < 0
            or (h > n + 1e-8).any()
            or (d < 0).any()
            or np.tril(d).any()
            or (d.sum(0) > h + 1e-8).any()
            or (d.sum(1) > h + 1e-8).any()
        ):
            raise ValueError("Invalid path capacities")

    def merge(self, widths):
        """One contiguous partition of the current list of pieces."""
        v = ids(widths)
        if not len(v) or v.sum() != len(self.h) or v.min() < 1:
            raise ValueError("Incomplete grouping")
        b = np.arange(len(v))[:, None] == np.repeat(np.arange(len(v)), v)
        links = b @ self.d @ b.T
        return Pieces(b @ self.lengths, b @ self.h - links.diagonal(), np.triu(links, 1))

    @property
    def total(self):
        return self.h.sum() - self.d.sum()

    @property
    def start(self):
        return self.h - self.d.sum(0)

    @property
    def end(self):
        return self.h - self.d.sum(1)

    def responses(self):
        return intervals(self.h, self.d)

    def value_and_gradient(self, exposure):
        """Evaluate the continuous extension. Only edge-wise expansion is monotone."""
        a = np.asarray(exposure)
        if a.shape != self.h.shape or np.any((a < 0) | (a > 1)) or not np.isfinite(a).all():
            raise ValueError("Expected one exposure in [0,1] per piece")
        gradient = self.h - (self.d + self.d.T) @ a
        return float(a @ self.h - a @ self.d @ a), gradient
