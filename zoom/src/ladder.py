"""Constrained paths of source intervals, preserving address identity at three reading levels."""

from dataclasses import dataclass

import numpy as np

from .excerpts import Aim
from .overview import BUDGETS
from .scope import Scope


@dataclass(frozen=True)
class Quote:
    sentence: int
    start: int
    stop: int


@dataclass
class Proposal:
    length: np.ndarray
    positions: np.ndarray
    valid: np.ndarray
    scope: Scope

    @classmethod
    def build(cls, length, caution):
        length = np.asarray(length)
        flags = np.asarray(caution)
        if (
            length.ndim != 1
            or not length.size
            or length.dtype.kind not in "ui"
            or np.any(length <= 0)
        ):
            raise ValueError("Check sentence lengths")
        if flags.shape != (length.sum(),) or flags.dtype != bool:
            raise ValueError("Check caution mask")
        # A forced gap after each sentence prevents a fake adjacency even between
        # two consecutive sampled spans. It consumes no display budget.
        length = length.astype(int)
        pos = np.arange(len(flags)) + np.repeat(np.arange(len(length)), length)
        valid = np.zeros(pos[-1] + 1, bool)
        valid[pos] = True
        marked = np.zeros(len(valid), bool)
        marked[pos] = flags
        seq = np.column_stack([length, np.ones_like(length)]).ravel()[:-1]
        return cls(length, pos, valid, Scope.from_cues(marked, seq))

    def quote(self, ids):
        ids = np.asarray(ids, dtype=int)
        if (
            ids.ndim != 1
            or np.any(np.diff(ids) <= 0)
            or (
                ids.size and (ids[0] < 0 or ids[-1] >= len(self.valid) or not self.valid[ids].all())
            )
        ):
            raise ValueError("Invalid visible positions")
        if ids.size == 0:
            return []
        borders = np.flatnonzero(np.diff(ids) > 1)
        ends = ids[np.r_[borders, len(ids) - 1]] + 1
        starts = ids[np.r_[0, borders + 1]]
        origin = np.r_[0, (self.length + 1).cumsum()[:-1]]
        addr = origin.searchsorted(starts, side="right") - 1
        rel = origin[addr]
        return [
            Quote(int(k), int(a), int(b))
            for k, a, b in zip(addr, starts - rel, ends - rel, strict=True)
        ]

    def level(self, scores, aim, cap):
        if len(scores) != len(self.positions):
            raise ValueError("Check proposal width")
        u, g = aim.scores(scores)
        site = np.zeros(len(self.valid))
        site[self.positions] = u
        edge = np.zeros(len(self.valid) - 1)
        take = np.diff(self.positions) == 1
        edge[self.positions[:-1][take]] = g[take]
        return Goal(self, aim, cap, site, edge)


@dataclass
class Goal:
    group: Proposal
    aim: Aim
    cap: int
    site: np.ndarray
    edge: np.ndarray

    def solve(self, required=(), allowed=None, algorithm=2):
        permit = self.group.valid
        if allowed is not None:
            present = np.zeros_like(permit)
            present[list(allowed)] = True
            permit = permit & present
        if not permit[list(required)].all():
            raise ValueError("Upper view excludes required words")
        a = self.aim
        u = self.site.copy()
        # The compulsory subset is closed and achieves at least -runs*fee/target.
        # Even at maximum denominator one forbidden site cannot reach this floor.
        penalty = (
            1.0
            + self.site.sum()
            + self.edge.sum()
            + a.runs * a.fee * (a.target + self.cap) / a.target
        )
        u[~permit] = -penalty
        decision = self.group.scope.select(
            u, self.edge, self.cap, a.runs, a.least, a.target, a.fee, required, algorithm
        )
        if not permit[decision[0]].all():
            raise ArithmeticError("Forbidden word was used")
        return tuple(decision[0])

    def value(self, ids):
        if not ids:
            return 0.0
        where = np.asarray(ids, dtype=int)
        together = np.diff(where) == 1
        adjacent = self.edge[where[:-1][together]].sum()
        runs = len(where) - together.sum()
        return (self.site[where].sum() + adjacent - runs * self.aim.fee) / (
            self.aim.target + len(where)
        )


@dataclass(frozen=True)
class Lens:
    aims: tuple[Aim, Aim, Aim]
    future: float = 0.0

    def __post_init__(self):
        if (
            len(self.aims) != 3
            or any(
                a.fee < 0
                or a.least < 1
                or a.runs < 1
                or a.target <= 0
                or min(a.mention, a.pair, a.focus, 1 - a.focus) < 0
                or not np.isfinite([a.fee, a.target, a.mention, a.pair, a.focus]).all()
                for a in self.aims
            )
            or (np.diff([a.runs for a in self.aims]) < 0).any()
            or (np.diff([a.least for a in self.aims]) > 0).any()
            or not 0 <= self.future <= 1
        ):
            raise ValueError("Invalid reading controls")

    def goals(self, group, pred, caps=BUDGETS):
        pred = np.asarray(pred, dtype=float)
        if (
            pred.shape != (len(group.positions), 3, 4)
            or np.any(np.diff(caps) < 0)
            or len(caps) != 3
        ):
            raise ValueError("Check score or budget shape")
        if self.future:
            brief = (1 - self.future) * pred[:, :2] + self.future * pred[:, 1:]
            pred = np.concatenate([brief, pred[:, 2:]], axis=1)
        return tuple(
            group.level(pred[:, j], a, b)
            for j, (a, b) in enumerate(zip(self.aims, caps, strict=True))
        )


def ladder(goals, mode="ascend"):
    if len(goals) != 3 or any(x.group is not goals[0].group for x in goals):
        raise ValueError("Expected three compatible goals")
    first, middle, last = goals
    if mode == "ascend":
        a = first.solve()
        b = middle.solve(a)
        return a, b, last.solve(b)
    if mode == "free":
        return tuple(g.solve() for g in goals)
    if mode == "center":
        b = middle.solve()
        return first.solve(allowed=b), b, last.solve(b)
    if mode == "descend":
        c = last.solve()
        b = middle.solve(allowed=c)
        return first.solve(allowed=b), b, c
    raise ValueError(mode)


def evaluate(goals, path):
    return np.array([g.value(ids) for g, ids in zip(goals, path, strict=True)])


def plan(goals, iterations=1, weights=(1.0, 1.0, 1.0)):
    """Finite restricted search, with a global upper bound from independent optima."""
    if type(iterations) is not int or iterations < 0:
        raise ValueError("Check number of passes")
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (3,) or np.min(weights) <= 0 or not np.isfinite(weights).all():
        raise ValueError("Check emphasis")
    cache = {}
    views = [{}, {}, {}]

    def move(j, lo=(), hi=None):
        k = j, lo, hi
        if k not in cache:
            x = goals[j].solve(lo, hi)
            cache[k] = x
            views[j].setdefault(x, goals[j].value(x))
        return cache[k]

    free = tuple(move(j) for j in range(3))
    a, b, c = free
    lead = move(1, a)
    tail = move(1, hi=c)
    seeds = [(a, lead, move(2, lead)), (move(0, hi=b), b, move(2, b)), (move(0, hi=tail), tail, c)]
    for chain in seeds:
        for _ in range(iterations):
            a, b, c = chain
            a1 = move(0, hi=b)
            c1 = move(2, b)
            b1 = move(1, a1, c1)
            if chain == (a1, b1, c1):
                break
            chain = a1, b1, c1
    # Longest compatible path through three layers. A prefix and suffix
    # are independent once the middle state is fixed.
    top = -np.inf
    chosen = None
    for b in views[1]:
        subset = set(b)
        one = [a for a in views[0] if subset.issuperset(a)]
        three = [c for c in views[2] if subset.issubset(c)]
        if not one or not three:
            continue
        a = max(one, key=views[0].get)
        c = max(three, key=views[2].get)
        score = weights @ np.array([views[0][a], views[1][b], views[2][c]])
        if score > top:
            top = score
            chosen = a, b, c
    upper = evaluate(goals, free)
    if chosen is None or np.any(evaluate(goals, chosen) > upper + 1.0e-7):
        raise ArithmeticError("Invalid relaxation")
    return chosen, dict(
        free=free,
        ascend=seeds[0],
        center=seeds[1],
        descend=seeds[2],
        bound=upper,
        solves=len(cache),
        vertices=sum(map(len, views)),
    )
