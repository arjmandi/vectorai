"""Whole-cell closure under signed rewards including forced and forbidden words."""

from dataclasses import dataclass

import numpy as np

from .bind import integer, merged
from .bind_cap import Solution, contained
from .guten import check
from .native import extension


@dataclass(frozen=True)
class Signed:
    cells: np.ndarray
    length: np.ndarray
    edges: np.ndarray
    mass: np.ndarray

    @classmethod
    def make(cls, spans, costs):
        v = integer(spans)
        x = np.asarray(costs)
        check(x.ndim == 1 and x.dtype.kind == "i" and v.shape == (len(x), 2))
        check((v[:, 0] < v[:, 1]).all() and sum(abs(int(w)) for w in x) < 1 << 60)
        bounds, index = np.unique(v.ravel(), return_inverse=True)
        pair = index.reshape(-1, 2)
        events = np.zeros(len(bounds), "i8")
        np.add.at(events, pair[:, 0], 1)
        np.add.at(events, pair[:, 1], -1)
        live = events.cumsum()[:-1] > 0
        cells = np.column_stack([bounds[:-1], bounds[1:]])[live]
        lengths = np.diff(bounds)[live]
        ptr = np.r_[0, live.cumsum()]
        edges = ptr[pair]
        prefix = np.r_[0, lengths.cumsum()]
        check(((prefix[edges[:, 1]] - prefix[edges[:, 0]]) == (v[:, 1] - v[:, 0])).all())
        return cls(cells, lengths, edges, x.astype("i8"))

    def decode(self, mask):
        return merged(self.cells[mask].tolist())

    def solve(self, budgets, *, required=None, allowed=None, direct=False):
        cap = integer(budgets)
        n = len(self.cells)
        take = np.zeros(n, bool) if required is None else np.asarray(required)
        use = np.ones(n, bool) if allowed is None else np.asarray(allowed)
        check(
            take.shape == use.shape == (n,)
            and take.dtype == use.dtype == bool
            and not (take & ~use).any()
        )
        free = use & ~take
        fixed = contained(take, self.edges)
        possible = contained(use, self.edges) & ~fixed
        offset = int(self.length[take].sum())
        check((cap >= offset).all())
        idx = np.r_[0, free.cumsum()]
        remaining = idx[self.edges[possible]]
        mask, score, pay, states, segments, visits = extension("gardenia").solve(
            self.length[free], remaining, self.mass[possible], cap - offset
        )
        x = np.broadcast_to(take, (len(cap), n)).copy()
        x[:, free] = mask
        score += int(self.mass[fixed].sum())
        pay += offset
        check((x @ self.length == pay).all() and (pay <= cap).all())
        for row, v in zip(x, score, strict=True):
            check(v == self.mass[contained(row, self.edges)].sum())
        return Solution(x, score, pay, states, segments, len(remaining), visits, 0)
