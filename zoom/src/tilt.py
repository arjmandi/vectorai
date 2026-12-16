"""Independent choices of opening, subsequent purchases and the final rank bonus."""

from dataclasses import dataclass

import numpy as np

from .beacon import full_fees, locate, require
from .beacon_field import POWERS, PRICES, SIZE
from .fusion import Decision, live, path
from .native import extension
from .trail import Access
from .verdict import PREMIUMS, forecast
from .verdict_policy import Answer

FEES = (-1.0, *PRICES)
SLOPES = tuple(i / 8 for i in range(17))
GATES = ("integral", "clairvoyant", "plain", "change", "gap", "start")
CLOCKS = ("source", "winner")
ANCHOR = ("source", 2, 32)
GOALS = ("guard", "point", "tokens", "cap", "mean")
FAMILIES = tuple(
    (c, g, offset) for c in ("old", *CLOCKS) for g in GATES for offset in (True, False)
)
PRIMARY = "old_integral_tilt_guard"


def family(c, g, offset):
    require((c, g, offset) in FAMILIES, "Unknown comparison")
    return c + "_" + g + ("_tilt" if offset else "_direct")


@dataclass(frozen=True)
class Policy:
    clock: str
    u: int
    v: int
    gate: str
    start: int
    step: int
    tilt: int

    def checked(self):
        require(
            self.clock in CLOCKS
            and (self.u, self.v) in PREMIUMS
            and self.gate in GATES
            and all(type(t) is int for t in (self.start, self.step, self.tilt))
            and 0 <= self.start < len(FEES)
            and 0 <= self.step < len(PRICES)
            and 0 <= self.tilt < len(SLOPES)
            and (self.gate != "start" or self.start == 0),
            "Invalid opening policy",
        )
        return self


def weights(order, u, v):
    require((u, v) in PREMIUMS, "Unknown premium")
    return 1.0 + u * (np.arange(8) >= 3) + v * (np.argsort(order, axis=1) >= 3)


def gains(model, locator):
    """Gross upper limits under the neural response model, using all sites in the integral."""
    n = len(locator)
    base = model.base[np.arange(n), locator]
    total = (model.null * model.pay).sum((1, 2))
    revealed = extension("offer").evaluate(
        model.base, model.pay[:, :, None], model.null[:, :, None], np.ones((n, 1, 8), "i"), False
    )[:, 0]
    require(
        np.max(base - revealed) < 1e-10 and np.max(revealed - total) < 1e-10, "Inconsistent gain"
    )
    return np.maximum(0.0, revealed - base), np.maximum(0.0, total - base)


class Inputs:
    """Only uncharged proposal arrays and frozen estimates. Cache common preparation on replay."""

    def __init__(self, view, est, law):
        self.view = view
        self.y = view.y
        self.est = est
        self.law = law
        self.pointer = locate(self.y)
        self.n = len(self.pointer)
        require(np.array_equal(self.pointer, est.pointer), "Wrong initial span")
        self.memo = {}

    def risk(self, gate, clock, u, v):
        require(gate in GATES and clock in CLOCKS and (u, v) in PREMIUMS, "Unsupported score")
        if gate == "start":
            return np.ones(self.n)
        if gate == "gap":
            field = self.est.field(clock, u, v)
            return np.maximum(0.0, field.weights.max(1) - field.fallback)
        if gate == "change":
            return np.maximum(
                0.0, 1.0 - self.est.winner[np.arange(self.n), self.pointer] * self.est.same
            )
        if gate == "plain":
            u = v = 0
        if (u, v) not in self.memo:
            self.memo[u, v] = gains(forecast(self.y, self.law, u, v), self.pointer)
        return self.memo[u, v][int(gate == "clairvoyant")]


class Scored:
    def __init__(self, y, callback, bonus):
        self.y = y
        self.call = callback
        self.score = np.full(y["prior"].shape, -np.inf)
        self.bonus = bonus
        self.price = full_fees(y)

    def __call__(self, i, j):
        reply = self.call(i, j)
        require(
            reply.shape == (len(i), 7)
            and np.isfinite(reply).all()
            and np.array_equal(reply[:, 6], self.price[i, j]),
            "Unpaid or incorrect answer",
        )
        self.score[i, j] = (
            self.y["prior"][i, j].astype(float)
            + 1.5 * (reply[:, 2].astype(float) - 0.5 * reply[:, 3].astype(float))
            + self.bonus[i, j]
        )
        return reply


def reader(x, r, callback, count=None, rank=None):
    """One action before each new observation. No terminal score enters the clock."""
    r.checked()
    w = weights(x.est.order, r.u, r.v)
    field = x.est.field(r.clock, r.u, r.v)
    call = Scored(x.y, callback, SLOPES[r.tilt] * np.log(w))
    if count is None:
        require(rank is None, "Unspecified ranking")
        # A compulsory clock is applied only to the rows cleared by the separate start gate.
        current = np.flatnonzero(x.risk(r.gate, r.clock, r.u, r.v) > FEES[r.start])
        mask = np.zeros(x.n, np.uint8)
        trace = np.zeros(x.n, np.uint32)
        bill = np.zeros(x.n)
        if len(current):
            from .beacon_field import Benefit

            act = live(
                getattr(x.est, r.clock)[current],
                Benefit(field.weights[current], field.fallback[current]),
                "time",
                None,
                PRICES[r.step],
                lambda i, j: call(current[i], j),
                lambda i, j, reply: x.view.chance(r.clock, "direct", current[i], j, reply),
            )
            mask[current], trace[current], bill[current] = act.mask, act.trace, act.billed
    else:
        require(type(count) is int and 0 <= count <= 8, "Bad fixed order")
        if rank is None:
            rank = np.argsort(-field.weights, axis=1, kind="stable")
        require(
            rank.shape == (x.n, 8)
            and rank.dtype.kind in "iu"
            and (np.sort(rank, axis=1) == np.arange(8)).all(),
            "Bad fixed order",
        )
        i = np.arange(x.n)
        trace = np.zeros(x.n, np.uint32)
        bill = np.zeros(x.n)
        for k in range(count):
            j = rank[:, k]
            bill += call(i, j)[:, 6]
            trace |= (j.astype(np.uint32) + 1) << (4 * k)
        mask = POWERS[rank[:, :count]].sum(1).astype(np.uint8)
    code = np.where(mask == 0, 2 * x.pointer, 2 * call.score.argmax(1) + 1).astype(np.uint8)
    return Answer(Decision(mask, trace, bill), code).checked(x.y)


def access(x, r, raw, count=None, rank=None):
    gate = Access(raw)
    result = reader(x, r, gate, count, rank)
    gate.match(result.act)
    return result


def line(est, prob, clock, u, v, fees=PRICES):
    """A complete path for tuning or checking spent actions only. All starts compulsory."""
    prior = getattr(est, clock)
    order, p, w, z, future = path(prior, est.field(clock, u, v), prob, "time")
    value = w[:, 1:] * future / z[:, 1:]
    reached = np.minimum.accumulate(value, axis=1)
    count = np.column_stack(
        [np.full(len(p), len(fees)), np.searchsorted(fees, reached, side="left")]
    )
    require(np.all(np.diff(count, axis=1) <= 0), "Unordered continuation decisions")
    return order, count


def check_cost(x, ans, count):
    require(
        np.array_equal(SIZE[ans.act.mask], count)
        and np.array_equal(
            ans.act.billed, (full_fees(x.y) * ((ans.act.mask[:, None] & POWERS) > 0)).sum(1)
        ),
        "Acquisition mismatch",
    )
