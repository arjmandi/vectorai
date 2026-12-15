"""Shared serving and offline selection logic. Always freeze purchases before final answers."""

from dataclasses import dataclass

import numpy as np

from .opportunity_net import distribution
from .second_features import features, posterior
from .second_offer import returns, simultaneous, strength, subsequent, summarize

COEFFICIENTS = (0.0, 0.5, 2.0)
METHODS = ("blind", "informed", "calibrated", "before", "after", "gate")
CAPS = (96, 128, 160, 192, 224, 256)
STRESS = (0, 1, 3, 7, 15, 31)
WEIGHTS = (0.0, 0.25, 1.0)
STARTS = (1, 2, 3, 4, 88, 112, 144, 176, 208)
BASES = (0, 96, 128, 160, 192)
DEFAULTS = ("balanced", "strict", "ordinary", "ordinary0")


def possible(start, cap):
    return start in STARTS and cap >= (BASES[start] if start < 5 else start)


def first_width(s, a, start, cap, blocks, model=None):
    if not possible(start, cap):
        raise ValueError("This first price is ineligible")
    if start <= 4:
        w = s.start(a, start)
    else:
        w = np.empty(len(s.lead), "i")
        for b in blocks:
            portion = type(s).from_inputs({k: v[b] for k, v in a.items()})
            w[b] = portion.start({k: v[b] for k, v in a.items()}, start, model)
    for b in blocks:
        while int(s.prices[b, w[b] - 1].sum()) > cap * len(b):
            if np.all(w[b] == 1):
                raise ValueError("Cannot fund the shortest first checks")
            w[b] = np.maximum(1, w[b] - 1)
    return w


def passes(s, a, first, model, method, coefficient, law=None, post=None):
    if method in ("before", "after"):
        x = features(a, s, first, method == "after")
        return model[method].estimate(x)[:, COEFFICIENTS.index(coefficient)]
    if law is None:
        law = distribution(model["net"], a, 8)
    if method == "blind":
        return summarize(s, simultaneous(s, first.width, law, coefficient))
    if method not in ("informed", "calibrated"):
        raise ValueError("Unknown gain model")
    if method == "calibrated" and post is None:
        post = posterior(features(a, s, first, True), model["coef"])
    return summarize(
        s, subsequent(s, first, law, coefficient, post if method == "calibrated" else None)
    )


def limit(s, first, cap, blocks, parts, op, track=False):
    budget = [int(len(b) * cap - first.cost[b].sum()) for b in blocks]
    if min(budget) < 0:
        raise ValueError("First verification used more than its allowance")
    choices = np.zeros(len(first.width), "i")
    details = []
    if op["method"] == "gate":
        gate = strength(first.reply)
        loc = s.labels.index(op["arm"])
        for b, left in zip(blocks, budget, strict=True):
            for i in b[np.argsort(gate[b], kind="stable")]:
                if s.charges[i, loc] <= left:
                    left -= s.charges[i, loc]
                    choices[i] = loc
        return choices, details
    g = returns(parts, op["weight"], op["stress"])
    from .allowance import choose

    for i, (b, left) in enumerate(zip(blocks, budget, strict=True)):
        item = choose(g[b], s.charges[b], left)
        choices[b] = item.actions
        if track:
            details.append(
                dict(
                    block=i,
                    n=len(b),
                    cap=cap,
                    budget=left,
                    spent=item.spent,
                    gain=item.gain,
                    upper=item.upper / item.den,
                    price=item.num / item.den,
                    active=item.active,
                    choices=item.candidates,
                    updates=item.transitions,
                )
            )
    return choices, details


@dataclass
class Payment:
    action: np.ndarray
    tokens: np.ndarray
    tasks: np.ndarray


def second_order(s, a, first, model, op):
    """Single block, hard cap, no argument for a potential second response."""
    parts = None
    if op["method"] != "gate":
        parts = passes(s, a, first, model, op["method"], op["coefficient"])
    cap = op["cap"]
    chosen, _ = limit(s, first, cap, [s.index], parts, op)
    price = first.cost + s.charges[s.index, chosen]
    if price.sum() > cap * len(s.index):
        raise ArithmeticError("Unfunded second wave")
    return Payment(chosen, price, s.plan[s.index, chosen])
