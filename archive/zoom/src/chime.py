"""Compute and execute one optimal clock rule, observing only committed purchases."""

from dataclasses import dataclass

import numpy as np

from .beacon import require
from .beacon_field import POWERS, SIZE, Benefit
from .native import extension
from .trail import verify_trace

EXACT, WEIGHT, PRIOR, NOW = range(4)
MODES = {"full": EXACT, "weight": WEIGHT, "prior": PRIOR, "now": NOW}
ROOT = 255
END = 8


@dataclass(frozen=True)
class Result:
    value: np.ndarray
    expected: np.ndarray
    slope: np.ndarray
    first: np.ndarray
    cells: np.ndarray
    lines: np.ndarray
    pieces: np.ndarray
    largest: np.ndarray
    mask: np.ndarray
    trace: np.ndarray


def solve(prior, field, prices, mode=EXACT, force=False, remaining=None, time=None, replay=None):
    n = len(prior)
    s = np.full(n, ROOT, np.uint8) if remaining is None else remaining
    t = np.full(n, np.inf) if time is None else time
    archive = np.empty((0, 0), float) if replay is None else replay
    require(
        n > 0
        and prior.shape == field.weights.shape == (n, 8)
        and field.fallback.shape == s.shape == t.shape == (n,)
        and s.dtype == np.uint8
        and s.min() > 0
        and t.min() >= 0
        and type(mode) is int
        and mode in MODES.values()
        and type(force) is bool
        and (replay is None or replay.shape == (n, 8)),
        "Bad clock arguments",
    )
    out = extension("chime").run(
        prior, field.weights, field.fallback, np.asarray(prices, float), mode, force, s, t, archive
    )
    return Result(*out)


@dataclass(frozen=True)
class Service:
    mask: np.ndarray
    trace: np.ndarray
    billed: np.ndarray
    initial: Result
    visits: np.ndarray
    actions: np.ndarray
    pieces: np.ndarray

    def checked(self):
        history = verify_trace(self.trace, self.mask)
        require(
            np.array_equal(np.where(self.mask > 0, history[:, 0], END), self.initial.first[0])
            and np.array_equal(self.billed > 0, self.mask > 0)
            and np.all(self.visits >= self.initial.cells[0])
            and np.all(self.actions >= self.initial.lines[0])
            and np.all(self.pieces >= self.initial.pieces[0])
            and np.all(self.visits <= 502)
            and np.all(self.pieces <= 9840),
            "Inconsistent record",
        )
        return self


def live(prior, field, price, mode, force, reader, transform):
    """Purchase the candidate, then estimate its time from that candidate alone."""
    n = len(prior)
    current = np.arange(n)
    t = np.full(n, np.inf)
    trace = np.zeros(n, np.uint32)
    mask = np.zeros(n, np.uint8)
    bill = np.zeros(n)
    visits, actions, pieces = np.zeros((3, n), np.uint32)
    for step in range(8):
        if not len(current):
            break
        local = Benefit(field.weights[current], field.fallback[current])
        state = solve(
            prior[current], local, [price], mode, force, np.bitwise_not(mask[current]), t[current]
        )
        if step == 0:
            initial = state
        visits[current] += state.cells[0]
        actions[current] += state.lines[0]
        pieces[current] += state.pieces[0]
        choice = state.first[0]
        active = choice < END
        i = current[active]
        j = choice[active].astype(int)
        if not len(i):
            break
        require(not np.any(mask[i] & POWERS[j]), "Repeat inspection")
        mask[i] |= POWERS[j].astype(np.uint8)
        trace[i] |= (j.astype(np.uint32) + 1) << (4 * step)
        response = reader(i, j)
        require(response.shape == (len(i), 7) and np.all(response[:, 6] > 0), "Unpaid observation")
        bill[i] += response[:, 6]
        times = transform(i, j, response)
        require(
            times.shape == i.shape and np.isfinite(times).all() and times.min() >= 0, "Bad time"
        )
        t[i] = np.minimum(t[i], times)
        current = i
    return Service(mask, trace, bill, initial, visits, actions, pieces).checked()


def blind(field, price, force):
    """Choose one set without seeing future times. Cost prediction is exact."""
    positive = field.weights > price
    bits = (positive @ POWERS).astype(np.uint8)
    zero = bits == 0
    if force:
        bits[zero] = POWERS[field.weights[zero].argmax(1)].astype(np.uint8)
    else:
        bits[field.value(bits, price) <= field.fallback] = 0
    return bits, field.value(bits, price), SIZE[bits]
