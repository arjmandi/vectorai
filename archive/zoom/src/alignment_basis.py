"""Positive combinations of precomputed position fields and their certificates."""

from dataclasses import dataclass

import numpy as np

from .alignment import ragged
from .alignment_screen import envelope
from .native import extension


@dataclass
class Dictionary:
    basis: np.ndarray
    pair: dict
    residual: dict
    samples: dict

    @classmethod
    def from_basis(cls, basis, grids=None):
        data = np.asarray(basis, "d")
        if (
            data.ndim != 4
            or data.shape[0] != 3
            or data.shape[-1] != data.shape[-2]
            or not np.isfinite(data).all()
        ):
            raise ValueError("Check templates")
        k = data.shape[-1] - 1
        if k < 1 or k & (k - 1):
            raise ValueError("The maximum grid must be dyadic")
        if grids is None:
            grids = [1 << j for j in range(k.bit_length() - 1)]
        x, y = np.triu_indices(k + 1)
        pair, delta, coarse = {}, {}, {}
        for r in grids:
            if r >= k or r < 1 or k % r:
                raise ValueError("Check coarse grid")
            h = k // r
            u, v = x % h, y % h
            a, b = x - u, y - v
            i, j = np.minimum(k, a + h), np.minimum(k, b + h)
            # Common rounding. At most three coefficients are nonzero.
            avg = (
                (h - np.maximum(u, v)) * data[..., a, b]
                + np.minimum(u, v) * data[..., i, j]
                + np.maximum(0, u - v) * data[..., i, b]
                + np.maximum(0, v - u) * data[..., a, j]
            ) / h
            gap = data[..., x, y] - avg
            diff = np.stack(
                [gap.max(-1), gap[..., x == 0].max(-1), gap[..., y == k].max(-1)], axis=1
            )
            delta[r] = np.ascontiguousarray(diff)
            coarse[r] = np.ascontiguousarray(data[:, :, ::h, ::h].reshape(3, len(data[0]), -1))
            both = np.array([[envelope(s, r) for s in group] for group in data])
            pair[r] = both.reshape(3, len(data[0]), -1)
        return cls(np.ascontiguousarray(data.reshape(3, len(data[0]), -1)), pair, delta, coarse)

    @property
    def bytes(self):
        return self.basis.nbytes + sum(
            a.nbytes for d in (self.pair, self.residual, self.samples) for a in d.values()
        )


@dataclass
class Reader:
    dictionary: Dictionary
    codes: np.ndarray
    weights: np.ndarray
    ids: tuple
    starts: np.ndarray
    scale: np.ndarray
    graph: object

    @classmethod
    def prepare(cls, dictionary, graph, codes, weights, offsets, factors):
        items = ragged([x for row in graph.levels for x in row])
        if codes.ndim != 4 or codes.shape[3] != dictionary.basis.shape[1]:
            raise ValueError("Check template count")
        return cls(
            dictionary,
            np.ascontiguousarray(codes, "d"),
            np.ascontiguousarray(weights, "d"),
            items,
            np.concatenate(offsets).astype("d"),
            np.concatenate(factors).astype("d"),
            graph.paths,
        )

    def run(self, grid=None, scalar=False, reuse=True, padding=1.0e-10):
        bundle = self.dictionary
        k = 1 << (self.weights.shape[-1] - 1)
        r = k if grid is None else grid
        if bundle.basis.shape[-1] != (k + 1) ** 2:
            raise ValueError("Mismatched grid")
        lookup = bundle.samples if scalar else bundle.pair
        if r != k and r not in lookup:
            raise ValueError("Undefined envelope")
        d = extension("alignment_basis").run(
            self.codes,
            bundle.basis,
            bundle.basis if r == k else lookup[r],
            bundle.basis if r == k else bundle.residual[r],
            self.weights,
            *self.ids,
            self.starts,
            self.scale,
            self.graph.left,
            self.graph.right,
            r,
            scalar,
            reuse,
            padding,
        )
        d["path"] = tuple(d["path"])
        return d
