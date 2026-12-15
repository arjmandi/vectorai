"""Run a two-wave recovery with no access to unrequested replies or truth."""

from dataclasses import dataclass

import numpy as np

from .paid_spans import Answers
from .recovery import Context, begin


@dataclass
class Fulfilled:
    answer: Answers
    opening: np.ndarray
    second: np.ndarray
    repeated: np.ndarray
    cost_first: int
    cost_return: int
    order: np.ndarray


def serve(a, policy, models, invoke, stamp=None):
    """Call invoke(row, column, width) after validating each entire block purchase."""
    c = Context(a)
    k = policy
    budget = int(k.cap * c.n)
    if k.cap < 0 or budget != k.cap * c.n:
        raise ValueError("Check token limit")
    billed = np.zeros(c.n, "i")
    visits = np.zeros(c.n, "i")
    calls = []

    def step(tag):
        if stamp is not None:
            stamp(tag)

    def pay(i, j, width):
        lengths = c.costs[i, j, width - 1]
        if len(calls) >= 2 or not (1 <= width.min() <= width.max() <= 4):
            raise ValueError("Invalid invoice")
        if billed.sum() + lengths.sum() > budget:
            raise ArithmeticError("Over budget before reading")
        if np.unique(i * c.m + j).size != len(i):
            raise ArithmeticError("Repeated purchase within wave")
        step("decision")
        y, fees = invoke(i, j, width)
        if (
            y.shape != (len(i), 5)
            or not np.isfinite(y).all()
            or (y[:, 0] < 0).any()
            or (y[:, 0] >= y[:, 1]).any()
            or not np.array_equal(fees, lengths)
        ):
            raise ValueError("Returned answer or price is invalid")
        calls.append(len(i))
        np.add.at(billed, i, lengths)
        np.add.at(visits, i, 1)
        return y

    blocks = [c.r]
    pre = None
    if not k.start.startswith("fixed"):
        pre = c.bids(models[k.start.split("-")[0]])
    step("prediction")
    w = c.start(k.start, k.cap, blocks, pre)
    reply = begin(c, w, pay)
    cost0 = int(billed.sum())
    pulse = c.odds(k.task, w, reply, models.get(k.task))
    step("prediction")
    mask = c.buy(w, pulse, k.cap, k.premium, blocks, k.solver)
    paid = np.full((*c.full.shape, 5), np.nan, "f")
    if (mask[c.r, c.first] & (w == 4)).any():
        raise ArithmeticError("Duplicate full charge")
    if mask.any():
        i, j = np.nonzero(mask)
        paid[i, j] = pay(i, j, np.full(len(i), 4, "i"))
    if not np.array_equal(billed, c.front[c.r, w] + np.sum(mask * c.full, axis=1)):
        raise ArithmeticError("Lost charge between waves")
    if sum(calls) != visits.sum():
        raise ArithmeticError("Lost observation between waves")
    pick, kind = next(c.choose(w, reply, mask, paid, [(k.z, k.u, k.adjust)]))
    second = mask[c.r, pick]
    if not (
        np.all(pick[~second] == c.first[~second])
        and np.all(kind[second] == 4)
        and np.array_equal(kind[~second], w[~second])
    ):
        raise ArithmeticError("Unpurchased reply selected")
    endpoints = reply[:, :2].copy()
    endpoints[second] = paid[c.r[second], pick[second], :2]
    result = Answers(
        pick,
        kind,
        endpoints[:, 0].astype(int),
        endpoints[:, 1].astype(int),
        visits,
        billed,
        len(calls),
        mask.sum(1),
    )
    again = mask[c.r, c.first] & (w > 0)
    repeated = int(c.full[c.r[again], c.first[again]].sum())
    step("decision")
    return Fulfilled(result, w, mask, again, cost0, repeated, c.order)
