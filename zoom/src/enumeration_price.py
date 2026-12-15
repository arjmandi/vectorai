"""Calibrate distinct names, the best path, and independent tags on the same passages."""

import math
from dataclasses import dataclass

import numpy as np

from .enumeration import canonical, intervals, normalize
from .membership import METHODS, endpoints, solve, vocabulary
from .native import extension

PRICES = tuple(k / 1000 for k in range(150, 751, 50))
NULLS = (1.0, 0.5, 2.0, 0.25, 4.0)
FEES = (0.0, -1.0, 1.0)
TEMP = (1.0, 0.75, 1.5)
PATH = tuple(i / 2 for i in range(-12, 13))
MINIMUM = 0.025
METHOD_LIST = (*METHODS, "path", "argmax")
DELTA = {"strict": 0.125, "center": 0.0, "wide": -0.125}


def path_scores(scores, prices=PATH):
    return extension("enumeration_path").solve(
        np.ascontiguousarray(scores, "d"), np.ascontiguousarray(prices, "d")
    )


def unique(request, spans):
    """Report one actual source interval per name, in source order."""
    out = {}
    for a, b in spans:
        if not 0 <= a < b <= len(request.words):
            raise ValueError("Answer address outside source")
        label = normalize(" ".join(request.words[a:b]))
        edge = int(a), int(b)
        if label not in out or edge < out[label]:
            out[label] = edge
    return tuple(sorted(out.values()))


def counts(gold, pred):
    hits = len(gold & pred) if pred else int(not gold)
    return hits, max(1, len(pred)), int(gold == pred)


@dataclass(frozen=True)
class Parameters:
    method: str
    temperature: float = 1.0
    fee: float = 0.0
    null: float = 1.0
    price: float = 0.35
    bonus: float = 0.0

    def __post_init__(self):
        if self.method not in METHOD_LIST:
            raise ValueError("Unknown decision")

    def decide(self, request, raw, names=("center",)):
        if self.method == "argmax":
            if raw.shape[1] != 3:
                raise ValueError("Argmax tags need three scores")
            spans = unique(request, intervals(raw.argmax(axis=1)))
            return {k: spans for k in names}
        if self.method == "path":
            fees = [self.fee + 8 * DELTA[k] for k in names]
            score, ptr, values = path_scores(endpoints(raw), fees)
            replies = {}
            for j, k in enumerate(names):
                spans = values[ptr[j] : ptr[j + 1]] if score[j] > self.bonus else ()
                replies[k] = unique(request, spans)
            return replies
        panel = solve(
            endpoints(raw, self.temperature, self.fee),
            vocabulary(request.words),
            MINIMUM,
            min(NULLS),
            exact=self.method == "any",
        )
        plan = panel.plan(self.method, self.null)
        replies = {}
        for k in names:
            price = self.level(k)
            selected = panel.spans[plan.choose(price)]
            replies[k] = unique(request, selected)
            if len(replies[k]) != len(selected):
                raise ArithmeticError("Duplicate normalized string")
        return replies

    def level(self, k):
        return round(self.price + DELTA[k], 3)


def curves(panel, request, gold):
    """Vectorize the same release rule over five choices and five null weights."""
    tall = np.zeros((len(METHODS), len(NULLS), len(PRICES), 3), dtype=np.int64)
    if not len(panel.spans):
        tall[...] = counts(gold, set())
        return tall
    p0 = panel.empty * np.asarray(NULLS)
    denom = p0 - math.expm1(-panel.logz)
    none = np.minimum(1, p0 / denom)
    valid = np.array([normalize(" ".join(request.words[i:j])) in gold for i, j in panel.spans])
    p = panel.table[:, : len(METHODS)].T
    values = np.minimum(1, p[:, None, :] / denom[None, :, None])
    order = np.argsort(-values, axis=-1, kind="stable")
    mass = np.take_along_axis(values, order, axis=-1)
    if not np.isfinite(mass).all():
        raise ValueError("Invalid probabilities")
    hit = valid[order].cumsum(axis=-1)
    wins = mass[:, :, 0] > none[None]
    if len(valid) > 1:
        surplus = mass.copy()
        surplus[:, :, 0] -= none[None]
        crest = (surplus.cumsum(axis=-1)[:, :, 1:] / np.arange(1, len(valid))).max(axis=-1)
        mass = np.where(wins[:, :, None], mass, np.minimum(mass, crest[:, :, None]))
    else:
        mass[:, :, 0] = 0
    mass[:, :, 0] = np.where(wins, np.inf, mass[:, :, 0])
    count = (mass[..., None] > PRICES).sum(axis=2)
    found = np.take_along_axis(hit, np.maximum(0, count - 1), axis=-1)
    tall[:, :, :, 0] = np.where(count == 0, int(not gold), found)
    tall[:, :, :, 1] = np.maximum(1, count)
    tall[:, :, :, 2] = (count == len(gold)) & ((count == 0) | (found == count))
    return tall


def path_curves(scores, request, gold):
    score, ptr, spans = path_scores(scores)
    totals = np.empty((len(PATH), len(PATH), 3), np.int64)
    silent = counts(gold, set())
    last_addr = last_result = None
    for j in range(len(PATH)):
        block = spans[ptr[j] : ptr[j + 1]]
        key = block.tobytes()
        if key != last_addr:
            last_result = counts(gold, canonical(request, block))
            last_addr = key
        totals[j] = np.where(np.less(PATH, score[j])[:, None], last_result, silent)
    return totals


class Sweep:
    def __init__(self):
        self.n = 0
        self.true = 0
        self.tags = np.zeros(3, np.int64)
        self.use_tags = None
        self.paths = np.zeros((len(PATH), len(PATH), 3), np.int64)
        self.tables = {
            (t, fee): np.zeros((len(METHODS), len(NULLS), len(PRICES), 3), np.int64)
            for t in TEMP
            for fee in FEES
        }

    def add(self, x, raw, gold):
        if len(x.words) != len(raw):
            raise ValueError("Input and predictions have different lengths")
        tag = raw.shape[1] == 3
        if self.use_tags is not None and tag != self.use_tags:
            raise ValueError("Mixed scoring formats")
        self.use_tags = tag
        self.n += 1
        self.true += max(1, len(gold))
        if tag:
            self.tags += counts(gold, canonical(x, intervals(raw.argmax(1))))
        scores = endpoints(raw)
        self.paths += path_curves(scores, x, gold)
        terms = vocabulary(x.words)
        for (t, fee), sums in self.tables.items():
            state = solve(endpoints(scores, t, fee), terms, MINIMUM, min(NULLS))
            sums += curves(state, x, gold)

    def options(self):
        for (t, fee), sums in self.tables.items():
            for i, method in enumerate(METHODS):
                for a, h in enumerate(NULLS):
                    for j, p in enumerate(PRICES):
                        yield Parameters(method, t, fee, h, p), sums[i, a, j]
        for j, fee in enumerate(PATH):
            for k, bonus in enumerate(PATH):
                yield Parameters("path", fee=fee, bonus=bonus), self.paths[j, k]
        if self.use_tags:
            yield Parameters("argmax"), self.tags


@dataclass(frozen=True)
class Option:
    arm: str
    epoch: int
    param: Parameters
    hits: int
    returned: int
    whole: int
    target: int
    n: int
    index: int

    def __post_init__(self):
        if not (
            self.epoch >= 1
            and 0 <= self.whole <= self.n
            and 1 <= self.n <= min(self.target, self.returned)
            and 0 <= self.hits <= min(self.returned, self.target)
            and self.index >= 0
        ):
            raise ValueError("Invalid score counts")

    @property
    def merit(self):
        from fractions import Fraction

        p = self.param
        return (
            Fraction(2 * self.hits, self.target + self.returned),
            self.whole,
            -self.epoch,
            -int(p.temperature != 1),
            -abs(p.fee),
            -abs(math.log2(p.null)),
            -abs(round(p.price * 1000) - 350),
            -abs(p.bonus),
            -self.index,
        )

    def row(self):
        from dataclasses import asdict

        values = asdict(self)
        values.update(values.pop("param"))
        return dict(**values, f1=float(self.merit[0]))

    @classmethod
    def parse(cls, row):
        from dataclasses import fields

        params = {f.name: float(row[f.name]) for f in fields(Parameters) if f.name != "method"}
        stats = {f.name: int(row[f.name]) for f in fields(cls) if f.name not in ("arm", "param")}
        option = cls(row["arm"], param=Parameters(row["method"], **params), **stats)
        if float(option.merit[0]) != float(row["f1"]):
            raise ValueError("Score and counts disagree")
        return option


def choose(options):
    """Retain the first enumerated writer for an otherwise exact tie."""
    return max(options, key=lambda x: x.merit)


def options(arm, epoch, sweep):
    for index, (param, values) in enumerate(sweep.options()):
        yield Option(arm, epoch, param, *map(int, values), sweep.true, sweep.n, index)
