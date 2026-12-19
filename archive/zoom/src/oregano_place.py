"""Maximum additive exposure on a protected source, with nested physical word intervals."""

import numpy as np

from .caraway_scope import Scope
from .fennel import covered
from .guten import WIDTHS, check
from .native import extension

ORDERS = ("short", "long", "middle", "free")


def join(items):
    runs = []
    for a, b in sorted(items):
        if runs and a <= runs[-1][1]:
            runs[-1] = (runs[-1][0], max(runs[-1][1], b))
        else:
            runs.append((a, b))
    return runs


def pin(scope, unit, limit=3):
    """First prefer a contiguous quotation, then the least costly legal split."""
    runs = join([scope.close(*p) for p in unit])
    if not runs:
        return []
    if runs[-1][1] - runs[0][0] <= WIDTHS[0]:
        return [(runs[0][0], runs[-1][1])]
    while len(runs) > limit:
        j = min(range(len(runs) - 1), key=lambda j: runs[j + 1][0] - runs[j][1])
        runs[j : j + 2] = [(runs[j][0], runs[j + 1][1])]
    return runs if sum(b - a for a, b in runs) <= WIDTHS[0] else []


class Page:
    def __init__(self, bits, guard):
        self.scope = Scope.make(bits, guard)
        self.n = len(bits)
        self.cuts = np.flatnonzero(self.scope.valid).astype("i")
        self.room = [(0, self.n)] if self.n else []
        self.solver = extension("oregano_place").Planner(self.cuts.tolist())
        self.filler = extension("fennel").Page(self.cuts.tolist())

    def compress(self, score):
        check(score.shape[-1] == self.n)
        return np.add.reduceat(score, self.cuts[:-1], axis=-1)

    def decorate(self, path, keep):
        room = self.room
        out = [None] * 3
        for i in (2, 1, 0):
            out[i] = self.filler.fill(path[i], room, WIDTHS[i])
            if keep:
                room = out[i]
        return out

    def solve(self, weight, lock, limit):
        maximum = self.solver.solve
        original, bounds = maximum(weight, lock, self.room, WIDTHS, limit)
        cache = {}

        def sub(i, fix, room):
            u = original[i]
            if covered(u, fix) and covered(room, u):
                return u
            key = i, tuple(fix), tuple(room)
            if key not in cache:
                cache[key] = maximum(weight, fix, room, [WIDTHS[i]], limit)[0][0]
            return cache[key]

        a, b, c = original
        second = sub(1, a, self.room)
        last = sub(2, second, self.room)
        mid = sub(1, lock, c)
        first = sub(0, lock, mid)
        paths = [
            [a, second, last],
            [first, mid, c],
            [sub(0, lock, b), b, sub(2, b, self.room)],
            original,
        ]
        return [self.decorate(v, i < 3) for i, v in enumerate(paths)], bounds


def pack(paths):
    x = np.full((len(paths), 3, 3, 2), -1, "i")
    for j, path in enumerate(paths):
        for h, runs in enumerate(path):
            if runs:
                x[j, h, : len(runs)] = runs
    return x


def included(runs, unit):
    hits = np.ones(runs.shape[:-2], bool)
    for u, v in unit:
        hits &= ((runs[..., 0] <= u) & (runs[..., 1] >= v)).any(-1)
    return hits


def audit(x, ids, scope, uniform, locks=None):
    n = len(x)
    check(x.shape == (n, 3, 3, 2))
    u, v = x[..., 0], x[..., 1]
    sel = u >= 0
    check((u[~sel] == -1).all() and (v[~sel] == -1).all())
    check((u[sel] < v[sel]).all() and (v <= len(ids)).all() and scope.valid[x].all())
    check((~sel[..., 1:] | (sel[..., :-1] & (v[..., :-1] < u[..., 1:]))).all())
    words = (v - u).sum(2)
    check((words <= WIDTHS).all())
    cuts = x[(x > 0) & (x < len(ids))]
    check((ids[cuts - 1] < ids[cuts]).all())
    contained = (
        (u[:, 1:, None, :] <= u[:, :-1, :, None]) & (v[:, 1:, None, :] >= v[:, :-1, :, None])
    ).any(-1)
    prior = (contained | ~sel[:, :-1]).all(-1)
    check(prior[uniform].all())
    if locks:
        for unit, j in locks:
            if unit and len(j):
                check(included(x[j], unit).all())
    return words, sel.sum(2), prior
