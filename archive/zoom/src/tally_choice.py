"""Calibrate mixtures of a path law and a classifier without rerunning the encoder."""

import math
from dataclasses import asdict, dataclass, replace
from itertools import product

import numpy as np

from .census import solve
from .enumeration import canonical, intervals, normalize
from .enumeration_price import (
    DELTA,
    FEES,
    MINIMUM,
    NULLS,
    PATH,
    PRICES,
    TEMP,
    Parameters,
    path_curves,
    unique,
)
from .membership import endpoints, vocabulary
from .tally_data import STAGES

TRUST = (0.0, 0.25, 0.5, 0.75, 1.0)
SETTINGS = tuple((a, b, c) for a, b, c in product(TRUST, TEMP, NULLS) if a > 0 or b == 1)
GRID = tuple(product(TEMP, FEES))
FAMILIES = ("count", "ordinary", "head", "path")
LEVELS = tuple(DELTA)
MIX = np.array(SETTINGS)
TARIFFS = np.array(PRICES)


def weights(z, h):
    if z.shape != (4,) or not np.isfinite(z[0]) or h.shape != (4,) or not np.isfinite(h).all():
        raise ValueError("Check count inputs")
    feasible = np.isfinite(z)
    a, b, c = MIX.T
    logits = (1.0 - a[:, None]) * z[None, feasible] + a[:, None] * h[None, feasible] / b[:, None]
    logits[:, 0] += np.log(c)
    raw = np.exp(logits - logits.max(axis=1, keepdims=True))
    out = np.zeros((len(a), 4))
    out[:, feasible] = raw / raw.sum(1, keepdims=True)
    return out


def release(raw, empty):
    """The inputs must already be sorted in decreasing order."""
    if raw.ndim != 2 or raw.shape[0] != len(empty) or raw.shape[1] == 0:
        raise ValueError("Expected at least one candidate")
    win = raw[:, 0] > empty
    if raw.shape[1] == 1:
        return np.where(win, np.inf, 0.0)[:, None]
    net = raw.copy()
    net[:, 0] -= empty
    limit = (net.cumsum(1)[:, 1:] / np.arange(1, raw.shape[1])).max(1)
    rates = np.minimum(raw, np.where(win, np.inf, limit)[:, None])
    rates[win, 0] = np.inf
    return rates


def sweep(panel, h, request, gold):
    w = weights(panel.logz, h)
    if panel.minimum > min(PRICES) or not len(panel.spans):
        raise ValueError("Need a complete menu at the lowest central charge")
    # Keep one leader per mixture and all candidates capable of being bought at
    # a central charge. Excluding the rest before sorting preserves every decision.
    active = panel.conditional.max(1) > min(PRICES)
    names = np.flatnonzero(active)
    top = []
    for group in np.array_split(w, max(1, math.ceil(w.shape[0] * len(active) / 1e6))):
        top.append(np.argmax(group @ panel.conditional.T, axis=1))
    ids = np.unique(np.concatenate([names, *top]))
    positive = np.array(
        [normalize(" ".join(request.words[i:j])) in gold for i, j in panel.spans[ids]]
    )
    values = np.minimum(1.0, w @ panel.conditional[ids].T)
    order = np.argsort(-values, axis=1, kind="stable")
    sorted_p = np.take_along_axis(values, order, axis=1)
    mass = release(sorted_p, w[:, 0])
    right = positive[order].cumsum(1)
    n = (mass[:, :, None] > TARIFFS[None, None, :]).sum(1)
    correct = np.take_along_axis(right, np.maximum(0, n - 1), axis=1)
    hits = np.where(n == 0, int(not gold), correct)
    return np.stack((hits, np.maximum(1, n), (n == len(gold)) & ((n == 0) | (hits == n))), axis=-1)


@dataclass(frozen=True)
class Decision:
    depth: int
    epoch: int
    trust: float = 0.0
    head: float = 1.0
    temperature: float = 1.0
    fee: float = 0.0
    null: float = 1.0
    price: float = 0.35
    path: bool = False
    bonus: float = 0.0

    def __post_init__(self):
        if self.depth not in STAGES or self.epoch not in range(1, 5):
            raise ValueError("Check depth and epoch")
        if self.path:
            if self.trust != 0 or self.fee not in PATH or self.bonus not in PATH:
                raise ValueError("Check whole-path decision")
        elif (
            (self.trust, self.head, self.null) not in SETTINGS
            or (self.temperature, self.fee) not in GRID
            or self.price not in PRICES
        ):
            raise ValueError("Outside calibrated grid")

    @classmethod
    def parse(cls, row):
        if str(row["path"]) not in ("True", "False"):
            raise ValueError("Unexpected method")
        return cls(
            **{
                k: int(row[k])
                if k in ("depth", "epoch")
                else row[k] == "True"
                if k == "path"
                else float(row[k])
                for k in cls.__dataclass_fields__
            }
        )

    def ablate(self):
        return replace(self, trust=0.0, head=1.0)

    def menu(self, request, raw):
        fields, heads = raw
        ix = STAGES.index(self.depth)
        table = solve(
            endpoints(fields[ix], self.temperature, self.fee), vocabulary(request.words), MINIMUM
        )
        prior = table.mixture(heads[ix], self.trust, self.head, self.null)
        return table, prior

    def decide(self, request, raw):
        if self.path:
            model = Parameters("path", fee=self.fee, bonus=self.bonus)
            return model.decide(request, raw[0][STAGES.index(self.depth)], LEVELS)
        panel, prior = self.menu(request, raw)
        return self.read(request, panel, prior)

    def read(self, request, panel, prior):
        plan = panel.plan(prior)
        output = {}
        for name, offset in DELTA.items():
            spans = panel.spans[plan.choose(round(self.price + offset, 3))]
            chosen = unique(request, spans)
            if len(chosen) != len(spans):
                raise ArithmeticError("Unexpected duplicate")
            output[name] = chosen
        if not set(output["strict"]) <= set(output["center"]) <= set(output["wide"]):
            raise ArithmeticError("Lost an earlier address")
        return output

    def order(self):
        if self.path:
            return self.epoch, abs(self.fee), abs(self.bonus)
        return (
            self.epoch,
            abs(math.log(self.temperature)),
            abs(self.fee),
            abs(math.log(self.null)),
            abs(round(self.price - 0.35, 3)),
            abs(math.log(self.head)),
            self.trust,
        )


@dataclass(frozen=True)
class Score:
    dec: Decision
    hits: int
    shown: int
    exact: int
    target: int

    @property
    def f1(self):
        return 2 * self.hits / (self.shown + self.target)

    def rank(self):
        return -self.f1, -self.exact, *self.dec.order()

    def row(self):
        return {
            **asdict(self.dec),
            "hits": self.hits,
            "shown": self.shown,
            "exact": self.exact,
            "target": self.target,
            "em_f1": self.f1,
        }


class Search:
    def __init__(self):
        self.target = 0
        self.n = 0
        self.menu = np.zeros((len(GRID), len(SETTINGS), len(PRICES), 3), np.int64)
        self.paths = np.zeros((len(PATH), len(PATH), 3), np.int64)
        self.rows = 0
        self.peak = 0

    def add(self, r, raw, head):
        gold = canonical(r.x, intervals(r.tags))
        tokens = vocabulary(r.x.words)
        self.target += max(1, len(gold))
        self.n += 1
        self.paths += path_curves(endpoints(raw), r.x, gold)
        for i, (temperature, fee) in enumerate(GRID):
            table = solve(endpoints(raw, temperature, fee), tokens, MINIMUM)
            self.rows += len(table.spans)
            self.peak = max(self.peak, len(table.spans))
            self.menu[i] += sweep(table, head, r.x, gold)

    def options(self, depth, epoch):
        if self.n <= 0:
            raise ValueError("No requests")
        for i, (t, f) in enumerate(GRID):
            for j, (trust, head, null) in enumerate(SETTINGS):
                for k, price in enumerate(PRICES):
                    dec = Decision(depth, epoch, trust, head, t, f, null, price)
                    yield Score(dec, *map(int, self.menu[i, j, k]), self.target)
        for i, f in enumerate(PATH):
            for j, b in enumerate(PATH):
                dec = Decision(depth, epoch, path=True, fee=f, bonus=b)
                yield Score(dec, *map(int, self.paths[i, j]), self.target)


def best(options):
    items = list(options)
    rules = {
        "count": lambda e: e.trust > 0,
        "ordinary": lambda e: not e.path and e.trust == 0,
        "head": lambda e: e.trust == 1,
        "path": lambda e: e.path,
    }
    return {k: min((v for v in items if take(v.dec)), key=Score.rank) for k, take in rules.items()}


def select(all_scores):
    final = STAGES[-1]
    free = {
        name: min((all_scores[epoch, final][name] for epoch in range(1, 5)), key=Score.rank)
        for name in FAMILIES
    }
    epoch = free["count"].dec.epoch
    output = {}
    for depth in STAGES:
        group = all_scores[epoch, depth]
        for name in FAMILIES:
            output[f"{name}{depth}"] = group[name].dec
        output[f"ablate{depth}"] = group["count"].dec.ablate()
    for name in ("ordinary", "head", "path"):
        output[f"{name}_free"] = free[name].dec
    return output
