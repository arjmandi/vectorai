"""Causal alternative to the response table. The decision has no handle to hidden labels."""

from dataclasses import dataclass

import numpy as np

from .paid_spans import Answers
from .radius import Offer
from .radius_buy import SCORES, choose_final, contribute, decisions
from .recovery import Context, begin


@dataclass
class Result:
    answer: Answers
    opening: np.ndarray
    second: np.ndarray
    incumbent: np.ndarray
    totals: np.ndarray
    order: np.ndarray
    expense: int
    second_expense: int


def serve(a, policy, models, invoke, stamp=None):
    if policy.score not in SCORES or policy.cap < 0 or int(policy.cap) != policy.cap:
        raise ValueError("Invalid reader request")
    c = Context(a)
    k = policy
    history = np.zeros(c.costs.shape, "i")
    batches = 0
    tokens = np.zeros(c.n, "i")
    limit = k.cap * c.n

    def mark(name):
        if stamp is not None:
            stamp(name)

    def pay(i, j, widths):
        nonlocal batches
        if not len(i) or batches >= 2 or (widths < 1).any() or (widths > 4).any():
            raise ValueError("Unsound requested order")
        bill = c.costs[i, j, widths - 1]
        if (
            len(np.unique(i * c.m + j)) != len(i)
            or (history[i, j, widths - 1] != 0).any()
            or bill.sum() + tokens.sum() > limit
        ):
            raise ArithmeticError("Payment cap or duplication")
        np.add.at(tokens, i, bill)
        history[i, j, widths - 1] = 1
        batches += 1
        mark("decision")
        y, charges = invoke(i.copy(), j.copy(), widths.copy())
        if (
            y.shape != (len(i), 5)
            or not np.isfinite(y).all()
            or (y[:, 0] < 0).any()
            or (y[:, 0] >= y[:, 1]).any()
            or not np.array_equal(charges, bill)
        ):
            raise ValueError("Incorrect observation or charge")
        return y

    block = [c.r]
    pre = None if k.opening.startswith("fixed") else c.bids(models[k.opening.split("-")[0]])
    w = c.start(k.opening, k.cap, block, pre)
    opening = begin(c, w, pay)
    a0 = Offer(c, w, opening)
    paid = int(tokens.sum())
    est = a0.forecast(k.law, models)
    mark("prediction")
    buy, fee, receipt = decisions(a0, est, block, k.mode, k.cap, k.premium)
    if (
        paid != a0.first_fee.sum()
        or paid + fee.sum() > limit
        or np.any((buy[c.r, c.first] > 0) & (buy[c.r, c.first] <= w))
    ):
        raise ArithmeticError("Budget or reuse error")
    i, j = np.nonzero(buy)
    extra = np.full((c.n, c.m, 2), -1, "i")
    scores = np.full((c.n, c.m, 1), np.nan)
    if len(i):
        y = pay(i, j, buy[i, j])
        extra[i, j] = y[:, :2]
        scores[i, j] = contribute(a0, models, i, j, buy[i, j], y, False, [k.score])
    base = contribute(a0, models, c.r, c.first, w, opening, True, [k.score])
    pos, width, retain = (v[:, 0] for v in choose_final(a0, buy, base, scores))
    spans = np.where(retain[:, None], opening[:, :2], extra[c.r, pos]).astype(int)
    if (spans[:, 0] < 0).any() or (spans[:, 1] <= spans[:, 0]).any():
        raise ValueError("Missing selected character offsets")
    visits = history.sum((1, 2))
    if not np.array_equal(tokens, a0.first_fee + fee) or not np.array_equal(
        visits, (w > 0) + (buy > 0).sum(1)
    ):
        raise ArithmeticError("Uncharged reply")
    out = Answers(pos, width, spans[:, 0], spans[:, 1], visits, tokens, batches, (buy > 0).sum(1))
    mark("decision")
    return Result(out, w, buy, retain, receipt, c.order, paid, int(fee.sum()))
