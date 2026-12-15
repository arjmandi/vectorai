"""Compute whole-book choices. Share lexical responses only between identical token streams."""

import numpy as np

from .bearings import boundaries, rank
from .compass import average, lexical, unit
from .compass_fit import Target


class Lexicon:
    def __init__(self, shared, packet):
        if shared.digest() != packet.binding or packet.ids is None:
            raise ValueError("Incompatible table or packet")
        self.base = packet
        self.shared = shared
        code, self.inv = np.unique(packet.ids, return_inverse=True)
        self.table = shared.table[code].astype(float)

    def verify(self, packet):
        if not (
            packet.binding == self.base.binding
            and np.array_equal(packet.ids, self.base.ids)
            and np.array_equal(packet.ptr, self.base.ptr)
            and np.array_equal(packet.df, self.base.df)
        ):
            raise ValueError("A different book cannot reuse lexical responses")

    def kernel(self, directions, ids, ptr, mode, limit=8):
        if mode not in ("tilt", "max") or limit < 1 or len(directions) != len(ids):
            raise ValueError("Incorrect lexical kernel")
        ptr = boundaries(ptr, len(ids))
        weight = self.base.idf(ids)
        u = unit(directions)
        rows = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))
        balanced = weight / np.add.reduceat(weight, ptr[:-1])[rows]
        result = np.zeros((len(ptr) - 1, len(self.base.bias)))
        for j in range(0, len(ids), limit):
            part = slice(j, j + limit)
            arr = lexical(u[part], self.table, self.inv, self.base.ptr, mode)
            np.add.at(result, rows[part], balanced[part, None] * arr)
        return result, average(u, ptr, weight)

    def scores(self, packet, term, query):
        self.verify(packet)
        if term.shape != (len(query), len(packet.bias)) or query.shape[1] != self.shared.width:
            raise ValueError("Wrong question dimensions")
        coords = self.shared.query[:, : packet.coef.shape[1]].astype(float)
        return (query @ coords) @ packet.coef.T + packet.bias + term * packet.lam


class Reference:
    def __init__(self, scores):
        self.target = Target(scores)
        self.order = rank(scores)
        values = np.take_along_axis(scores, self.order[:, 7:9], axis=1)
        self.gap = values[:, 0] - values[:, 1]

    def metrics(self, scores):
        """Columns are additive except for subsequent normalization of energies."""
        result = self.target.compare(scores)
        order = rank(scores)
        center = scores - scores.mean(axis=1, keepdims=True)
        delta = center - self.target.center
        linf = np.max(np.abs(delta), axis=1)
        exact = result.overlap == 1
        norm_safe = 2 * result.loss < self.gap**2
        max_safe = 2 * linf < self.gap
        range_safe = np.ptp(delta, axis=1) < self.gap
        if np.any((norm_safe | max_safe | range_safe) & ~exact):
            raise ArithmeticError("Invalid address certificate")
        measures = np.column_stack(
            (
                result.loss,
                result.energy,
                result.overlap,
                self.gap,
                linf,
                exact,
                norm_safe,
                max_safe,
                range_safe,
            )
        )
        return order, measures
