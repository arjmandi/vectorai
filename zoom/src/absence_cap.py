"""A causal two-step allocation with a hard batch cap and a reserve for future decisions."""

from dataclasses import dataclass

import numpy as np

from .absence_policy import KNOTS, masses, stage_one, stage_two

RULES = ("reserve", "positive", "share", "direct", "risk", "confidence", "myopic", "stop")
BUDGETS = (400, 500, 625, 750, 875)


def weights(length):
    length = np.asarray(length)
    if (
        length.ndim != 1
        or len(length) == 0
        or not np.issubdtype(length.dtype, np.integer)
        or np.any(length <= 0)
        or np.any(length > 512)
    ):
        raise ValueError("Check input length")
    return length.astype(np.int64)


def extra(length, budget):
    if not 334 <= budget <= 1000:
        raise ValueError("Infeasible budget")
    n = int(length.sum())
    return n * 3 * int(budget) // 1000 - n


def ranked(v, cost, amount, minimum=-np.inf, ordered=False):
    """Use only the current book of orders. Never spend the same token twice."""
    if not len(v) == len(cost) or amount < 0 or not np.isfinite(v).all() or np.any(cost <= 0):
        raise ValueError("Check proposal")
    order = np.arange(len(cost)) if ordered else np.argsort(-v, kind="stable")
    accept = np.zeros(len(v), bool)
    for i in order:
        if v[i] > minimum and int(cost[i]) <= amount:
            accept[i] = True
            amount -= int(cost[i])
            if not amount:
                break
    return accept


def second_law(first):
    mean = first[:, 1].clip(-2, 2) - first[:, 0].clip(-2, 2)
    prob = masses(first[:, 3:])
    knots = KNOTS[None, :] + (mean - prob @ KNOTS)[:, None]
    return knots, prob


def price_for(early, later, prob, cost, amount):
    """Invert expected spend by sorting the two threshold measures together."""
    if (
        len(early) != len(cost)
        or early.shape != (len(cost),)
        or later.shape != prob.shape
        or later.shape[0] != len(early)
        or prob.ndim != 2
        or amount < 0
        or not np.all(prob >= 0)
        or not np.allclose(prob.sum(1), 1)
        or not np.isfinite(early).all()
        or not np.isfinite(later).all()
        or not (cost > 0).all()
    ):
        raise ValueError("Invalid forecast")
    cut = np.r_[early, np.minimum(early[:, None], later).ravel()]
    votes = np.r_[cost, (cost[:, None] * prob).ravel()]
    order = np.argsort(-cut, kind="stable")
    total = np.cumsum(votes[order])
    i = int(np.searchsorted(total, amount, side="right"))
    return float(cut[order[i]]) if i < len(order) else -np.inf


def base(name):
    if name not in RULES:
        raise ValueError("Unknown budget rule")
    return "option" if name in ("reserve", "positive", "share", "stop") else name


@dataclass(frozen=True)
class Allocation:
    name: str
    budget: int
    ratio: float = 1.0
    price: float = 0.0

    def __post_init__(self):
        if self.budget not in BUDGETS or self.name not in RULES:
            raise ValueError("Unknown policy")
        if not 0 <= self.ratio <= 1 or not np.isfinite(self.price):
            raise ValueError("Check cutoff")

    def first(self, prediction, margin, length):
        cost = weights(length)
        cap = extra(cost, self.budget)
        w = cost / 64.0
        score = stage_one(prediction, margin, base(self.name), w)
        if self.name == "direct":
            chosen = ranked(score, 2 * cost, cap)
        elif self.name in ("reserve", "positive"):
            knots, prob = second_law(prediction)
            tariff = price_for(score, knots / w[:, None], prob, cost, cap)
            if self.name == "positive":
                tariff = max(tariff, 0.0)
            chosen = ranked(score, cost, cap, tariff)
        elif self.name == "stop":
            chosen = ranked(score, cost, cap, self.price, ordered=True)
        else:
            chosen = ranked(score, cost, int(cap * self.ratio))
        left = cap - int(cost[chosen].sum())
        if left < 0 or self.name == "direct" and int(cost[chosen].sum()) > left:
            raise ArithmeticError("Overspent at first decision")
        return chosen, left

    def second(self, prediction, margin, length, left):
        cost = weights(length)
        if self.name == "direct":
            if cost.sum() > left:
                raise ArithmeticError("Direct jumps require two payments")
            return np.ones(len(cost), bool)
        score = stage_two(prediction, margin, base(self.name), cost / 64.0)
        if self.name == "stop":
            return ranked(score, cost, left, self.price, ordered=True)
        return ranked(score, cost, left, 0.0 if self.name == "positive" else -np.inf)

    def simulate(self, first, second, x, y, length):
        selected, room = self.first(first, x, length)
        out = 1 + selected.astype("B")
        if selected.any():
            move = self.second(second[selected], y[selected], length[selected], room)
            out[selected] += move
        if int(out @ length) > int(length.sum()) * 3 * self.budget // 1000:
            raise ArithmeticError("Overspent on replay")
        return out
