"""Declare distinct writing strategies and freeze a pair on validation only."""

from dataclasses import dataclass, replace
from itertools import product

import numpy as np

from .portrait import ensure

PAST = (
    "specialist",
    "repeat",
    "half",
    "half_sum",
    "effect_joint_50",
    "match_mean_100",
    "prior_joint_50",
    "effect_own_50",
)
MODES = ("balance", "slope", "column", "own", "frozen", "none")
ORDERS = ("forward", "backward", "restart")
DIRECTIONS = ("learned", "words", "uniform")
CREDITS = ("blend", "prior", "effect")


@dataclass(frozen=True)
class Rule:
    kind: str
    order: str
    share: float
    weight: float
    direction: str = "learned"
    credit: str = "blend"

    @property
    def restart(self):
        return self.order == "restart"

    def __post_init__(self):
        ensure(
            self.kind in MODES
            and self.order in ORDERS
            and self.share in (0.0, 0.5, 1.0)
            and self.weight in (0.0, 0.5, 1.0)
            and self.direction in DIRECTIONS
            and self.credit in CREDITS
            and (self.kind == "none") == (self.weight == 0)
        )
        if self.kind == "none" or self.share == 0:
            ensure(self.direction == "learned")
        if self.kind == "none":
            ensure(self.share == 0)

    @property
    def label(self):
        suffix = "" if self.direction == "learned" else "_" + self.direction
        suffix += "" if self.credit == "blend" else "_" + self.credit
        return (
            f"{self.kind}_{self.order}_{round(100 * self.share)}_{round(100 * self.weight)}"
            + suffix
        )


def validation():
    recipes = [
        Rule(k, o, t, w)
        for k, o, t, w in product(("balance", "column", "own"), ORDERS[:2], (0.5, 1.0), (0.5, 1.0))
    ]
    recipes.extend(Rule("none", o, 0, 0) for o in ORDERS[:2])
    return {p.label: p for p in recipes}


def select(scores):
    names = validation()
    floor = scores["specialist"]["rougeL"] - 0.003

    def winner(balanced):
        candidates = [k for k, p in names.items() if (p.kind == "balance") == balanced]
        feasible = [k for k in candidates if scores[k]["rougeL"] >= floor]
        fields = ("top", "rougeL") if feasible else ("rougeL", "top")
        return max(feasible or candidates, key=lambda k: tuple(scores[k][t] for t in fields))

    return winner(True), winner(False)


def evaluation(main, control):
    menu = validation()
    p = menu[main]
    q = menu[control]
    ensure(p.kind == "balance" and q.kind != "balance")
    options = [
        p,
        q,
        replace(p, order=ORDERS[1 - ORDERS.index(p.order)]),
        replace(p, order="restart"),
        *(replace(p, kind=k) for k in MODES[1:-1]),
        *(replace(p, direction=d) for d in DIRECTIONS[1:]),
        replace(p, share=0.0),
        replace(p, share=1.0),
        Rule("none", p.order, 0.0, 0.0),
        *(replace(p, credit=d) for d in CREDITS[1:]),
    ]
    return {r.label: r for r in options}


def reading(c, tier, rule):
    a = c.scores["prior"][:, 0]
    b = c.scores["effect"][:, tier]
    if rule.credit == "prior":
        return a
    if rule.credit == "effect":
        return b
    return (a + b) / 2


def normalize(values, eligible):
    v = values[eligible]
    ensure(len(v) > 0 and np.isfinite(v).all())
    return (values - v.mean()) / max(1e-6, v.std())
