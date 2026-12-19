"""Freeze the development menu and charge every paragraph before giving credit."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from .influence import SYSTEMS
from .race_review import NAMES
from .reading_budget import log_wait
from .role_policy import CAPS

PLANS = (8, 24, 48, 64, 96)
STRENGTH = (0.5, 0.75, 1.0)
PRICE = (0.5, 0.75, 1.0, 1.25)
LINKS = ("fixed96", "pairs_64_blend_1_0.5")
COLS = ("complete", "fraction")


@dataclass(frozen=True)
class Plan:
    method: str
    depth: int
    version: str
    gain: float
    price: float

    def __post_init__(self):
        if self.method == "plain":
            if (self.depth, self.version, self.gain, self.price) != (0, "none", 0.0, 1.0):
                raise ValueError("Frozen price changed")
            return
        if (
            self.depth not in PLANS
            or self.gain not in STRENGTH
            or self.price not in PRICE
            or self.method not in SYSTEMS
            or self.version not in variants(self.method)
        ):
            raise ValueError("Unknown combination")

    @property
    def key(self):
        return f"{self.method}_{self.depth}"

    def scores(self, s, delta):
        if s.shape != delta.shape or not np.isfinite(s).all() or not np.isfinite(delta).all():
            raise ValueError("Invalid corrected scores")
        return s + self.gain * delta

    def priority(self, s, w, delta):
        return self.scores(s, delta) - self.price * log_wait(w, 1024)

    @classmethod
    def read(cls, r):
        return cls(r["method"], int(r["depth"]), r["version"], float(r["gain"]), float(r["price"]))


def variants(method):
    if method not in SYSTEMS:
        raise ValueError("Unknown update")
    return NAMES if method == "paid" else ("tree",)


PLAIN = Plan("plain", 0, "none", 0.0, 1.0)


def menu():
    return [
        Plan(k, d, r, g, p)
        for k in SYSTEMS
        for d in PLANS
        for r in variants(k)
        for g in STRENGTH
        for p in PRICE
    ]


def choose(tab):
    by_plan = {Plan.read(t): t for t in tab}
    if (
        set(by_plan) != set(menu())
        or len(tab) != len(by_plan)
        or not np.isfinite([r["reward"] for r in tab]).all()
    ):
        raise ValueError("Incomplete fitted menu")
    selected = []
    for name in SYSTEMS:
        best = []
        for d in PLANS:
            options = [(p, t) for p, t in by_plan.items() if p.depth == d and p.method == name]
            _, r = min(
                options,
                key=lambda item: (-item[1]["reward"], item[0].gain, item[0].price, item[0].version),
            )
            best.append(r)
        top = max(r["reward"] for r in best)
        peak = min(r["depth"] for r in best if r["reward"] == top)
        cheap = min(r["depth"] for r in best if r["reward"] >= top - 0.01)
        selected.extend(
            dict(**r, peak=int(r["depth"] == peak), efficient=int(r["depth"] == cheap))
            for r in best
        )
    return selected


def grade(mask, cost, hits, count, mode):
    if (
        mode not in ("single", "nested")
        or mask.dtype != bool
        or mask.shape != (len(cost), len(CAPS[mode]), cost.shape[1])
    ):
        raise ValueError("Check positions")
    if (
        cost.shape != hits.shape
        or count.shape != (len(cost),)
        or cost.min() < 1
        or count.min() < 1
        or count.max() > 4
    ):
        raise ValueError("Invalid evidence cost")
    words = np.sum(mask * cost[:, None, :], axis=2)
    if np.any(words > CAPS[mode]) or np.any(mask[:, :-1] & ~mask[:, 1:]):
        raise ArithmeticError("Exceeded word cap or lost a previous selection")
    known = np.bitwise_count(np.bitwise_or.reduce(hits[:, None, :] * mask, axis=2))
    if np.any(known > count[:, None]):
        raise ArithmeticError("Unrecognized support")
    return dict(
        complete=known == count[:, None],
        fraction=known / count[:, None],
        any=known > 0,
        items=mask.sum(2),
        words=words,
    )


def diagnostics(s, hits, reviewed):
    if s.shape != hits.shape or reviewed.shape != s.shape or reviewed.dtype != bool:
        raise ValueError("Observe the correct addresses")
    target = hits > 0
    prob = expit(s)
    nll = np.logaddexp(0, s) - target * s
    return dict(
        logloss=nll.sum(1),
        unseen_loss=(nll * ~reviewed).sum(1),
        brier=((prob - target) ** 2).sum(1),
        predicted=prob.sum(1),
        actual=target.sum(1),
        unseen=(target & ~reviewed).sum(1),
    )


def cases():
    keys = [
        ("field_64", f"{v}_64", pop, k)
        for v in SYSTEMS
        if v != "field"
        for pop in ("primary", "four")
        for k in COLS
    ]
    keys.extend(("field_64", v, "primary", k) for v in LINKS for k in COLS)
    if len(keys) != 20:
        raise ArithmeticError("Missing comparisons")
    return keys
