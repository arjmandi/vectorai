"""A deployable grid controller. The first call sees forecasts only, each reply one observation."""

from dataclasses import dataclass, fields

import numpy as np

from .beacon import require
from .beacon_field import POWERS, SIZE
from .lantern import CELL
from .native import extension
from .opportunity import signal
from .trail import verify_trace

GRIDS = (8, 32, 128)
SIZES = (2, 5, 15)
TOL = 1e-4
CHECK = 2e-10
ROOT, END = 255, 8


class Reader:
    """One local response debited before disclosure. No hidden observations enter the planner."""

    def __init__(self, y, raw):
        n = len(y["question"])
        require(
            raw.shape == (n, 8, 7) and y["starts"].shape == y["ends"].shape == (n, 8),
            "Wrong observations",
        )
        self.__raw = raw
        self.__cheap = np.stack((y["starts"], y["ends"]), axis=2)
        self.mask = np.zeros(n, np.uint8)
        self.bill = np.zeros(n)

    def __call__(self, i, j):
        require(0 <= i < len(self.mask) and 0 <= j < 8, "Unexpected read")
        require(not self.mask[i] & (1 << j), "Already bought")
        self.mask[i] |= np.uint8(1 << j)
        q = self.__raw[i, j]
        require(q[6] > 0, "Empty response")
        self.bill[i] += q[6]
        return int(signal(self.__cheap[i, j], q))

    def verify(self, solution):
        require(
            np.array_equal(self.mask, solution.mask)
            and np.all((self.bill == 0) == (self.mask == 0)),
            "Incorrect bill",
        )


@dataclass(frozen=True)
class Solution:
    lower: np.ndarray
    upper: np.ndarray
    expected: np.ndarray
    reference: np.ndarray
    margin: np.ndarray
    first: np.ndarray
    edge: np.ndarray
    knots: np.ndarray
    actions: np.ndarray
    lookups: np.ndarray
    storage: np.ndarray
    mesh: np.ndarray
    mask: np.ndarray
    trace: np.ndarray
    attempts: np.ndarray

    @property
    def gap(self):
        return np.maximum(0, self.upper - self.lower)

    def apriori(self, price, curved):
        h = self.edge / self.mesh
        if curved:
            h = h * (2 - 1 / self.mesh)
        return price * h * 7

    def checked(self, price, curved):
        trace = verify_trace(self.trace, self.mask)
        require(
            all(np.isfinite(getattr(self, f.name)).all() for f in fields(self))
            and np.all(self.first == np.where(self.mask == 0, END, trace[:, 0]))
            and np.all(self.lower >= 0)
            and np.all(self.lower <= self.upper + CHECK)
            and np.all(self.reference >= -CHECK)
            and np.all(self.expected >= -CHECK)
            and np.all(self.reference <= 8 + CHECK)
            and np.all(self.expected <= 8 + CHECK)
            and np.all(self.gap <= self.apriori(price, curved) + CHECK)
            and np.all(self.attempts >= 1)
            and np.all(self.knots >= self.attempts)
            and np.all(self.knots <= (254 * self.mesh + 1) * self.attempts)
            and np.all(self.actions >= self.knots)
            and np.all(self.actions <= 8 * self.knots)
            and np.all(self.lookups <= 15 * self.actions),
            "Inconsistent lower controller or work totals",
        )
        return self

    def binary(self, exact):
        certified = self.margin > CHECK
        require(
            np.all(self.lower <= exact.value[0] + CHECK)
            and np.all(self.upper >= exact.value[0] - CHECK)
            and np.all(self.first[certified] == exact.first[0, certified]),
            "Exact solution outside bounds or incorrect initial action",
        )

    def cut(self, sl):
        return Solution(*(getattr(self, f.name)[sl] for f in fields(self)))


def execute(law, field, price, callback, grids=GRIDS, curved=True, tolerance=TOL):
    """Refine using only forecasted gaps. After committing, call back for each purchased reply."""
    n = len(law.prior)
    h = law.states
    require(
        n > 0
        and h in SIZES
        and law.prior.shape == field.weights.shape == (n, 8)
        and law.yes.shape == law.no.shape == (n, 8, h)
        and field.fallback.shape == (n,)
        and type(grids) is tuple
        and len(grids) > 0
        and all(type(g) is int and 1 <= g <= 4096 for g in grids)
        and tuple(sorted(set(grids))) == grids
        and type(curved) is bool
        and np.isfinite(tolerance)
        and tolerance >= 0,
        "Wrong input grid",
    )
    plans = [extension("prism").Plan(g, h, curved, float(price)) for g in grids]
    records = np.empty((n, 11))
    mask = np.zeros(n, np.uint8)
    trace = np.zeros(n, np.uint32)
    mesh = np.zeros(n, np.int32)
    attempts = np.zeros(n, np.int32)
    codes = CELL[h]
    for i in range(n):
        for attempt, (plan, g) in enumerate(zip(plans, grids, strict=True), 1):
            arg = plan.fit(law.prior[i], field.weights[i], field.fallback[i], law.yes[i], law.no[i])
            if attempt == 1:
                records[i] = arg
            else:
                records[i, :7] = arg[:7]
                records[i, 7:10] += arg[7:10]
                records[i, 10] = arg[10]
            if arg[1] - arg[0] <= tolerance or attempt == len(plans):
                mesh[i] = g
                attempts[i] = attempt
                j = arg[5]
                break
        subset, knot, mark, reads = ROOT, 0, 0, 0
        while j != END:
            require(reads < 8 and subset & (1 << j), "Invalid purchase")
            mark |= (j + 1) << (4 * reads)
            reads += 1
            q = callback(i, j)
            require(isinstance(q, (int, np.integer)) and 0 <= q < 15, "Invalid paid response")
            subset, knot, j = plan.reply(subset, knot, int(codes[q]))
        mask[i] = ROOT ^ subset
        trace[i] = mark
    return Solution(*records.T, mesh, mask, trace, attempts).checked(price, curved)


def combine(paths, price, curved=True, tolerance=TOL):
    """Choose one already computed policy per question using only the gap, never actual replies."""
    require(len(paths) == len(GRIDS) and tolerance >= 0, "Wrong refinement")
    n = len(paths[0].lower)
    for record, g in zip(paths, GRIDS, strict=True):
        require(
            len(record.lower) == n and np.all(record.mesh == g) and np.all(record.attempts == 1),
            "Can only combine independent solves",
        )
    step = np.full(n, len(paths) - 1)
    for k in reversed(range(len(paths) - 1)):
        step[paths[k].gap <= tolerance] = k
    args = {}
    for f in fields(Solution):
        values = np.stack([getattr(z, f.name) for z in paths])
        if f.name in ("knots", "actions", "lookups", "attempts"):
            values = np.cumsum(values, axis=0)
        args[f.name] = values[step, np.arange(n)]
    return Solution(**args).checked(price, curved)


def compare(left, right):
    for f in fields(Solution):
        require(
            np.array_equal(getattr(left, f.name), getattr(right, f.name)),
            "Changed execution for " + f.name,
        )


def information_check(coarse, fine):
    require(
        np.all(coarse.lower <= fine.upper + CHECK),
        "Finer response cannot lower the optimum under the model",
    )


def replay(signals):
    require(signals.ndim == 2 and signals.shape[1] == 8, "Malformed replay")
    return lambda i, j: int(signals[i, j])


def conceal(signals, mask):
    return np.where((mask[:, None] & POWERS) > 0, signals, END * 2)


def usage(answer):
    return SIZE[answer.mask]
