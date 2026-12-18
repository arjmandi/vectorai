"""Integer bounds on the predicted number of complete visible answers in a nested display."""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from .caraway_scope import Scope
from .guten import WIDTHS, check
from .native import extension
from .oregano_place import join, pack, pin

SCALE = 1 << 24
METHODS = ("cross", "parts", "cycle", "ends", "outer")
ORDER = ("short", "long", "long_fill", "middle", "middle_fill")
HISTORY = (
    "short",
    "context",
    "source",
    "upper",
    "chosen",
    "calls",
    "moved",
    "payment48",
    "payment112",
    "payment224",
)


def masses(prob):
    check(
        prob.ndim == 1 and (prob >= 0).all() and (len(prob) == 0 or abs(prob.sum() - 1.0) < 1.0e-10)
    )
    if not len(prob):
        return np.zeros(0, dtype="i")
    x = prob * SCALE
    q = np.floor(x).astype("i")
    remainder = SCALE - int(q.sum())
    check(0 <= remainder <= len(q))
    q[np.argsort(-(x - q), kind="stable")[:remainder]] += 1
    check((q >= 0).all() and q.sum() == SCALE and (np.abs(x - q) < 1.0 + 1.0e-9).all())
    return q


def distribution(score, temp=1.0):
    check(temp > 0 and score.ndim == 1 and np.isfinite(score).all())
    if not len(score):
        return np.array([]), 1.0
    z = score.astype(float) / temp
    a = logsumexp(z)
    p = np.exp(z - a)
    return p, float(np.exp(-np.logaddexp(a, 0.0)))


def close(guard, b):
    rows = []
    for i in range(len(b.counts)):
        rows.append(join([guard.close(*p) for p in b.unit(i)]))
    return rows


@dataclass
class Results:
    baseline: np.ndarray
    path: np.ndarray
    free: np.ndarray
    history: np.ndarray
    cost: np.ndarray

    @property
    def score(self):
        return self.history[:, :3].sum(1)

    @property
    def gap(self):
        return self.history[:, 3] - self.score

    def validate(self, steps, cap):
        check(
            self.baseline.shape == (len(ORDER), 3, 3, 2)
            and self.path.shape == self.free.shape == (steps, 3, 3, 2)
        )
        check(self.history.shape == (steps, len(HISTORY)) and (self.history >= 0).all())
        check(
            (self.gap >= 0).all()
            and (np.diff(self.score) >= 0).all()
            and (np.diff(self.history[:, 3]) <= 0).all()
        )
        check((np.diff(self.history[:, 5]) >= 3).all() and (self.history[:, 5] >= 3).all())
        check((self.history[:, 4] < len(ORDER) * np.arange(1, steps + 1)).all())
        check((np.diff(self.history[:, :3], axis=1) >= 0).all() and (self.score <= 3 * SCALE).all())
        check((self.path[:, :, :, 0] >= 0).sum(-1).max() <= cap)
        return self


class Solver:
    def __init__(self, cuts, units, lock, center, budgets=WIDTHS, limit=3):
        self.limit = limit
        self.units = units
        self.engine = extension("moringa").Planner(
            list(cuts), units, lock, list(budgets), int(center), limit
        )

    @classmethod
    def make(cls, p, b, i, guard="wide", use=True, limit=3):
        scope = Scope.make(p.bits, guard)
        unit = b.unit(i)
        lock = pin(scope, unit, limit) if use else []
        return cls(np.flatnonzero(scope.valid), close(scope, b), lock, unit[0][0], limit=limit)

    def solve(self, integer, kind="cross", steps=1):
        check(kind in METHODS and steps >= 1 and steps <= 17 and integer.dtype.kind in "iu")
        check(
            integer.shape == (len(self.units),) and (integer >= 0).all() and integer.sum() <= SCALE
        )
        path, free, history, price = self.engine.solve(integer.tolist(), kind, steps)
        n = len(ORDER)
        return Results(
            pack(path[:n]),
            pack(path[n:]),
            pack(free),
            np.asarray(history, "i8"),
            np.asarray(price, "i"),
        ).validate(steps, self.limit)


def audit_mass(layout, unit, mass):
    check(layout.shape[-2:] == (3, 2) and len(unit) == len(mass))
    total = np.zeros(layout.shape[:-2], "i8")
    a, z = layout[..., 0], layout[..., 1]
    for v, w in zip(unit, mass, strict=True):
        if not w:
            continue
        yes = np.ones(total.shape, bool)
        for i, j in v:
            yes &= ((a <= i) & (z >= j)).any(-1)
        total += int(w) * yes
    return total
