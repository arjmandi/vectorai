"""Rigorous in real arithmetic, with explicit padding for the floating-point study."""

from dataclasses import dataclass

import numpy as np

from .alignment import ragged
from .native import extension


def envelope(surface, grid, interpolation=True):
    return extension("alignment_screen").envelope(surface, grid, 2 if interpolation else 1)


def tail_bounds(coefficients):
    """Minimum and maximum of c dot z for monotone 0 <= z_i <= 1."""
    s = np.r_[0.0, np.cumsum(np.asarray(coefficients)[::-1])]
    return s.min(), s.max()


@dataclass
class Screen:
    signals: tuple
    weights: np.ndarray
    items: tuple
    offsets: np.ndarray
    factor: np.ndarray
    paths: object

    @classmethod
    def from_graph(cls, graph, signals, weights, offsets, factors):
        ids = ragged([row for level in graph.levels for row in level])
        return cls(
            tuple(np.ascontiguousarray(t, dtype="d") for t in signals),
            np.ascontiguousarray(weights, dtype="d"),
            ids,
            np.concatenate(offsets).astype("d"),
            np.concatenate(factors).astype("d"),
            graph.paths,
        )

    def verify(self):
        """Check model preconditions once outside the repeated query timer."""
        if not len(self.signals) or self.signals[0].ndim != 4:
            raise ValueError("Check number of levels")
        k = self.signals[0].shape[-1] - 1
        if k <= 0 or k & (k - 1) or self.weights.shape != (len(self.signals), 3, k.bit_length()):
            raise ValueError("Expect dyadic scores")
        if not np.isfinite(self.weights).all():
            raise ValueError("Invalid coefficients")
        for t in self.signals:
            if t.shape != self.signals[0].shape or not np.isfinite(t).all():
                raise ValueError("Invalid table")
            if (
                np.triu(np.diff(t, axis=-1)).min() < -1e-10
                or np.triu(np.diff(t, axis=-2), k=1).max() > 1e-10
            ):
                raise ValueError("The overlap enclosure needs interval monotonicity")
        return self

    def run(self, start=None, kind="dense", jump=True, reuse=True, padding=1e-10):
        flag = {"dense": 0, "overlap": 1, "interpolate": 2}[kind]
        if start is None:
            start = self.signals[0].shape[-1] - 1
        d = extension("alignment_screen").solve(
            self.signals,
            self.weights,
            *self.items,
            self.offsets,
            self.factor,
            self.paths.left,
            self.paths.right,
            start,
            flag,
            jump,
            reuse,
            padding,
        )
        d["path"] = tuple(d["path"])
        return d
