"""The Bellman solver sees only a set, a density and forecast parameters."""

from dataclasses import dataclass

import numpy as np

from .beacon import require
from .beacon_field import POWERS, SIZE, Benefit
from .lantern import CELL
from .native import extension
from .opportunity import signal

EXACT, PRIOR, WEIGHT, IMMEDIATE, ALWAYS, PERFECT = range(6)
METHODS = (EXACT, PRIOR, WEIGHT, IMMEDIATE, ALWAYS, PERFECT)
EMPTY = np.empty((0, 0), np.uint8)


def history(trace):
    require(trace.dtype == np.uint32, "Wrong action representation")
    return ((trace[..., None] >> (4 * np.arange(8, dtype=np.uint32))) & 15).astype(np.int32) - 1


def verify_trace(trace, mask):
    h = history(trace)
    valid = h >= 0
    require(
        h.shape[:-1] == mask.shape
        and mask.dtype == np.uint8
        and np.all(h < 8)
        and not np.any(~valid[..., :-1] & valid[..., 1:]),
        "Wrong action sequence",
    )
    packed = np.bitwise_or.reduce(np.where(valid, POWERS[np.maximum(h, 0)], 0), axis=-1)
    require(
        np.array_equal(packed, mask) and np.array_equal(valid.sum(-1), SIZE[mask]),
        "Repeated read or incorrect mask",
    )
    return h


@dataclass(frozen=True)
class Result:
    value: np.ndarray
    expected: np.ndarray
    reference: np.ndarray
    first: np.ndarray
    visits: np.ndarray
    mask: np.ndarray
    trace: np.ndarray


def solve(
    law, field, prices, mode=EXACT, force=False, remaining=None, density=None, observations=None
):
    """The optional observations are for controlled design-only replay through the same solver."""
    n = len(law.prior)
    require(
        mode in METHODS
        and type(force) is bool
        and type(mode) is int
        and field.weights.shape == (n, 8)
        and (mode >= IMMEDIATE or law.states == 2),
        "Wrong Bellman parameters",
    )
    r = np.full(n, 255, np.uint8) if remaining is None else remaining
    z = np.ones(n) if density is None else density
    require(
        r.shape == (n,)
        and r.dtype == np.uint8
        and r.min() > 0
        and z.shape == (n,)
        and np.isfinite(z).all()
        and np.min(z) >= -2e-12,
        "Bad information state",
    )
    obs = EMPTY if observations is None else observations
    require(
        obs.dtype == np.uint8 and obs.ndim == 2 and (obs.size == 0 or obs.shape == (n, 8)),
        "Incorrect response representation",
    )
    values = extension("trail").run(
        law.prior,
        field.weights,
        field.fallback,
        law.yes,
        law.no,
        np.asarray(prices, float),
        mode,
        force,
        r,
        z,
        obs,
    )
    return Result(*values)


@dataclass(frozen=True)
class Record:
    mask: np.ndarray
    trace: np.ndarray
    visits: np.ndarray
    value: np.ndarray
    expected: np.ndarray
    reference: np.ndarray
    density: np.ndarray
    billed: np.ndarray

    def checked(self):
        verify_trace(self.trace, self.mask)
        require(
            np.all(self.visits > 0)
            and np.isfinite(self.density).all()
            and self.density.min() >= -2e-12
            and np.all(self.billed >= 0)
            and np.all((self.billed == 0) == (self.mask == 0)),
            "Incorrect paid record",
        )
        return self


def sequential(y, law, field, price, mode, force, callback, oracle=None):
    """At each step identify a nonempty purchase before disclosing its answer."""
    n = len(law.prior)
    require((mode == PERFECT) == (oracle is not None), "Truth is restricted to the ideal control")
    mask = np.zeros(n, np.uint8)
    trace = np.zeros(n, np.uint32)
    density = np.ones(n)
    billed = np.zeros(n)
    calls = np.zeros(n, np.uint32)
    current = np.arange(n)
    initial = None
    for step in range(8):
        if not len(current):
            break
        subset = law.cut(current)
        parameters = Benefit(field.weights[current], field.fallback[current])
        decision = solve(
            subset,
            parameters,
            [price],
            mode,
            force,
            np.bitwise_not(mask[current]),
            density[current],
        )
        calls[current] += decision.visits[0]
        if initial is None:
            initial = decision
        choices = decision.first[0]
        active = choices < 8
        i, j = current[active], choices[active].astype(int)
        if not len(i):
            break
        require(not np.any(mask[i] & POWERS[j]), "Repeated position")
        trace[i] |= (j.astype(np.uint32) + 1) << (4 * step)
        mask[i] |= POWERS[j].astype(np.uint8)
        reply = callback(i, j)
        require(
            reply.shape == (len(i), 7) and np.isfinite(reply).all() and np.all(reply[:, 6] > 0),
            "Incorrect paid observations",
        )
        billed[i] += reply[:, 6]
        if mode == PERFECT:
            truth = oracle(i, j)
            require(truth.shape == j.shape and truth.dtype == bool, "Wrong disclosure")
            density[i] -= law.prior[i, j]
            current = i[~truth]
        else:
            local = np.column_stack((y["starts"][i, j], y["ends"][i, j]))
            response = CELL[law.states][signal(local, reply)]
            likelihood = law.yes[i, j, response] / law.no[i, j, response]
            density[i] += law.prior[i, j] * (likelihood - 1)
            current = i
    return Record(
        mask,
        trace,
        calls,
        initial.value[0],
        initial.expected[0],
        initial.reference[0],
        density,
        billed,
    ).checked()


class Access:
    """Keep the caller's purchased set separate from the planner. Check each release."""

    def __init__(self, paid):
        require(paid.ndim == 3 and paid.shape[1:] == (8, 7), "Invalid paid table")
        self.__paid = paid
        self.mask = np.zeros(len(paid), np.uint8)
        self.active = np.ones(len(paid), bool)
        self.receipts = np.zeros(len(paid))
        self.round = 0

    def __call__(self, i, j):
        n = len(self.mask)
        require(
            self.round < 8
            and i.ndim == 1
            and i.shape == j.shape
            and i.dtype.kind in "iu"
            and j.dtype.kind in "iu"
            and len(i) > 0
            and 0 <= i.min() <= i.max() < n
            and 0 <= j.min() <= j.max() < 8
            and np.all(i[1:] > i[:-1]),
            "Invalid request",
        )
        require(
            self.active[i].all() and not np.any(self.mask[i] & POWERS[j]), "Reopened or repeated"
        )
        self.round += 1
        self.active.fill(False)
        self.active[i] = True
        self.mask[i] |= POWERS[j].astype(np.uint8)
        record = self.__paid[i, j].copy()
        self.receipts[i] += record[:, 6]
        return record

    def match(self, action):
        require(
            np.array_equal(action.mask, self.mask)
            and np.array_equal(action.billed, self.receipts)
            and self.round == SIZE[action.mask].max(),
            "Payment mismatch",
        )
