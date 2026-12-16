"""Training-only counterfactual paths and price effects, distinct from the ordinary reader."""

from dataclasses import dataclass

import numpy as np

from .beacon import require, validate_paid
from .beacon_field import POWERS, PRICES
from .chime_fit import positions
from .native import extension
from .overtake import BONUS, RULES, strength
from .tilt import FEES, weights
from .tilt_grid import Events, grades


@dataclass
class Grid:
    order: np.ndarray
    chosen: np.ndarray
    bids: np.ndarray

    def reaches(self, continuation=PRICES):
        crossed = np.minimum.accumulate(self.bids[:, 1:], axis=1)
        return np.column_stack(
            (
                np.full(len(crossed), len(continuation)),
                np.searchsorted(continuation, crossed, side="left"),
            )
        )

    def simulate(self, free, risk, op, fee):
        n = len(self.order)
        i = np.arange(n)
        depth = np.where(risk > op, (self.bids[:, 1:] > fee).cumprod(1).sum(1) + 1, 0)
        prefix = np.arange(8)[None, :] < depth[:, None]
        mask = (POWERS[self.order] * prefix).sum(1).astype(np.uint8)
        code = np.where(depth == 0, 2 * free, 2 * self.chosen[i, depth - 1] + 1).astype(np.uint8)
        trace = (
            ((self.order.astype(np.uint32) + 1) * prefix) << (4 * np.arange(8, dtype=np.uint32))
        ).sum(1)
        return mask, code, trace.astype(np.uint32)

    def events(self, book, free, grade=None, continuation=PRICES):
        n = book.n
        require(
            n == len(self.order)
            and n <= 8192
            and (book.fees == np.floor(book.fees)).all()
            and len(continuation) > 0
            and np.all(np.diff(continuation) > 0),
            "Bad design set",
        )
        reach = self.reaches(continuation)
        z = grades(book) if grade is None else grade
        i = np.arange(n)
        score = z[i[:, None], 2 * self.chosen + 1]
        initial = z[i, 2 * free]
        totals = np.r_[0, 0, initial.sum(0)]
        changes = np.diff(score, axis=1, prepend=initial[:, None, :])
        t = np.take_along_axis(book.fees, self.order, axis=1).astype(np.int64)
        a, b = np.nonzero(reach)
        data = np.column_stack((np.ones(len(a), np.int64), t[a, b], changes[a, b]))
        return Events(
            n,
            book.flags.sum(0),
            reach[a, b] - 1,
            np.zeros(len(a), int),
            a,
            data,
            totals,
            len(continuation),
            1,
        )


class Paths:
    def __init__(self, reader, raw):
        validate_paid(reader.y, raw)
        self.reader = reader
        self.raw = strength(raw)
        self.posterior = reader.x.after(*positions(reader.y), raw.reshape(-1, 7)).reshape(-1, 8)
        self.native = extension("overtake")

    def get(self, c, u, v, tilt):
        a = self.reader
        w = weights(a.locator, u, v)
        z = BONUS[tilt] * np.log(w)
        return Grid(
            *self.native.run(
                a.p, a.missing, w, a.prior, z, self.raw, self.posterior, *a.scores, RULES.index(c)
            )
        )

    def check(self, raw, rule):
        trial = self.reader.replay(raw, rule)
        w = weights(self.reader.locator, rule.u, rule.v)
        risk = self.reader.start(w, rule.reason)
        road = self.get(rule.rule, rule.u, rule.v, rule.tilt)
        mask, code, trace = road.simulate(
            self.reader.pointer, risk, FEES[rule.start], PRICES[rule.step]
        )
        require(
            np.array_equal(mask, trial.act.mask)
            and np.array_equal(code, trial.code)
            and np.array_equal(trace, trial.act.trace),
            "Reader and charged path disagree",
        )
        return trial
