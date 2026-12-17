"""Independent and conditional hard word limits for complete quotations."""

from dataclasses import dataclass

import numpy as np

from .bind import Field, Line, check, integer
from .native import extension


@dataclass(frozen=True)
class Solution:
    take: np.ndarray
    gain: np.ndarray
    spent: np.ndarray
    states: int
    diagonals: int
    traversals: int
    visits: int
    dropped: int


def contained(mask, edges):
    out = np.r_[0, np.cumsum(~mask)]
    return out[edges[:, 0]] == out[edges[:, 1]]


@dataclass(frozen=True)
class Layout:
    line: Line
    cells: np.ndarray
    length: np.ndarray
    edges: np.ndarray
    mass: np.ndarray
    rank: np.ndarray
    level: np.ndarray

    @classmethod
    def from_field(cls, field: Field, spans, mass):
        v = field.prices
        line = field.line
        u = integer(mass)
        keep = u > 0
        a = line.lift(spans)[keep]
        first = np.argsort(v[:, 0], kind="stable")
        cells = v[first, :2].copy()
        length = cells[:, 1] - cells[:, 0]
        if len(v):
            e = np.column_stack(
                [cells[:, 0].searchsorted(a[:, 0]), cells[:, 1].searchsorted(a[:, 1]) + 1]
            )
            check((e[:, 0] < e[:, 1]).all() and (e[:, 1] <= len(cells)).all())
            p = np.r_[0, length.cumsum()]
            check((cells[e[:, 0], 0] == a[:, 0]).all() and (cells[e[:, 1] - 1, 1] == a[:, 1]).all())
            check(np.array_equal(p[e[:, 1]] - p[e[:, 0]], a[:, 1] - a[:, 0]))
            order = first
            level = np.r_[0, (v[1:, 2:] != v[:-1, 2:]).any(1).cumsum()][order]
        else:
            check(not len(a))
            e = np.empty((0, 2), "i8")
            order = level = first
        return cls(line, cells, length, e, u[keep], order, level)

    def decode(self, selected):
        return self.line.read(self.cells[selected].tolist())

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
        usable = use & ~take
        legal = contained(use, self.edges)
        known = contained(take, self.edges)
        idx = np.r_[0, usable.cumsum()]
        u = legal & ~known
        a = idx[self.edges[u]]
        spent = int(self.length[take].sum())
        check((cap >= spent).all())
        chosen, gain, cost, *counts = extension("bind_cap").solve(
            self.length[usable], a, self.mass[u], cap - spent, direct
        )
        z = np.broadcast_to(take, (len(cap), n)).copy()
        z[:, usable] = chosen
        gain += int(self.mass[known].sum())
        cost += spent
        check((cost <= cap).all() and np.array_equal(cost, z @ self.length))
        for found, want in zip(z, gain, strict=True):
            check(want == self.mass[contained(found, self.edges)].sum())
        return Solution(z, gain, cost, *counts)

    def bracket(self, budget):
        """Two price-optimal sets sandwiching the hard cap. No rounding of rates."""
        check(budget >= 0)
        if self.length.sum() <= budget:
            a = np.ones(len(self.length), bool)
            return a, a.copy()
        order = np.argsort(self.rank)
        k = np.searchsorted(np.cumsum(self.length[order]), budget, side="right")
        u = self.level[order[k]]
        return self.level < u, self.level <= u

    def sequence(self, budgets, policy):
        check(policy in ("forward", "backward", "price", "independent"))
        cap = integer(budgets)
        check(cap.ndim == 1 and len(cap) > 0 and (np.diff(cap) > 0).all())
        if policy == "independent":
            return self.solve(cap)
        selected = np.zeros((len(cap), len(self.cells)), bool)
        gains = np.zeros(len(cap), dtype="i8")
        costs = np.zeros_like(gains)
        total = np.zeros(5, dtype="i8")
        required = np.zeros(len(self.cells), bool)
        allowed = ~required
        for j in reversed(range(len(cap))) if policy == "backward" else range(len(cap)):
            if policy == "price":
                low, high = self.bracket(int(cap[j]))
                allowed = high
                required = required | low
            result = self.solve([cap[j]], required=required, allowed=allowed)
            selected[j] = result.take[0]
            gains[j] = result.gain[0]
            costs[j] = result.spent[0]
            total += [
                result.states,
                result.diagonals,
                result.traversals,
                result.visits,
                result.dropped,
            ]
            if policy == "backward":
                allowed = selected[j]
            else:
                required = selected[j]
        check(not (selected[:-1] & ~selected[1:]).any())
        return Solution(selected, gains, costs, *total.tolist())
