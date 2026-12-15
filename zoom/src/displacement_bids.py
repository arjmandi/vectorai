"""Choose additional reviews by their estimated signed effects on the answer returned."""

from dataclasses import dataclass

import numpy as np

from .allowance import choose
from .recovery import SCALE, Context, begin, norm, predict

FAMILIES = ("integral", "now", "positive", "rare", "previous")
PREVIOUS = ("need", "source", "path")
INITIAL = ("lift", "extend", "blend", "answer", "local")
AIMS = ("ordinary", "protected")
CAPS = (96, 112, 128, 144, 160, 192, 224, 256)
FIRST_LIMITS = (48, 64, 80, 96, 112, 128, 144, 160)
RANK = (0, 3, 7, 15, 31)
ORIGINAL = (1.5, 0.0, 0.0, 0.0)
SECONDARY = (2.25, -0.5, -2.0, 2.0)
SCREENS = (ORIGINAL, SECONDARY)


@dataclass(frozen=True)
class Plan:
    initial: str
    task: str
    harm: float
    premium: int
    cap: int
    solver: str = "direct"
    z: float = 1.5
    u: float = 0.0
    adjust: float = 0.0
    shift: float = 0.0

    @property
    def name(self):
        a = self.initial, self.task, self.harm, self.premium, self.cap, self.solver
        return "/".join([*(str(k) for k in a), *(f"{x:g}" for x in self.rule)])

    @property
    def rule(self):
        return self.z, self.u, self.adjust, self.shift

    @property
    def family(self):
        if self.task in PREVIOUS:
            return "previous"
        if self.task.endswith("_rare"):
            return "rare"
        if self.task == "instant":
            return "now"
        if not self.harm:
            return "positive"
        return "integral"


def estimate(c, key, models):
    if key in ("answer", "local"):
        return c.bids(models[key])
    if key == "blend":
        return (estimate(c, "lift", models) + estimate(c, "extend", models)) / 2
    hi, lo = models[key]
    v = c.bids(hi) - c.bids(lo)
    if key == "lift":
        v[:, 0] = 0
    elif key == "extend":
        v[c.front == c.front[:, -1:]] = 0
        v = -v
    else:
        raise ValueError("Check opening method")
    return v


def initialize(c, name, cap, blocks, data=None):
    if name.startswith("fixed"):
        return c.start(name, cap, blocks)
    key, ceiling = name.split("-")
    if (
        key not in INITIAL
        or data is None
        or data.shape != c.front.shape
        or not np.isfinite(data).all()
        or int(ceiling) < 0
    ):
        raise ValueError("Invalid opening bids")
    pay = np.rint(SCALE * data).astype("i")
    out = np.zeros(c.n, "i")
    for g in blocks:
        out[g] = choose(pay[g], c.front[g], min(int(ceiling), cap) * len(g)).actions
    return c.literal(out)


def forecasts(c, task, w, y, models):
    if task in PREVIOUS:
        return c.odds(task, w, y, models[task]), np.zeros_like(c.full, float)
    x = c.inputs(w, y)
    return tuple(predict(model, x).reshape(c.full.shape) for model in models[task])


def select(c, cfg, w, predicted, blocks):
    up, down = predicted
    if not np.isfinite(up).all() or not np.isfinite(down).all() or not 0 <= cfg.harm <= 1:
        raise ValueError("Invalid predicted effects")
    values = np.maximum(0, up - cfg.harm * down)
    return c.buy(w, values, cfg.cap, cfg.premium, blocks, cfg.solver)


def competition(c, w, y, active, read):
    """Reuse the unrounded scores for every prespecified terminal ranking."""
    before = np.zeros_like(active)
    i, j = c.r, c.first
    before[i, j] = ~active[i, j] & (w > 0)
    if (active[i, j] & (w == 4)).any():
        raise ValueError("Duplicate full read")
    visible = before | active
    rate = np.full(active.shape, -np.inf)
    rate[active] = norm(read[active])
    rate[i, j] = np.where(before[i, j], norm(y), rate[i, j])
    if not np.isfinite(rate[visible]).all():
        raise ValueError("Missing or invalid reply")
    return rate, before & (w < 4)[:, None], ~visible.any(1)


def resolve(c, w, active, seen, rule):
    z, u, adjust, shift = rule
    rate, short, empty = seen
    if not z > 0 or not np.isfinite(rule).all():
        raise ValueError("Invalid final rule")
    value = c.a["prior"] + z * rate + u * c.a["head"][:, :, 2]
    value += adjust * short + shift * (c.rank >= 3)
    j = value.argmax(1)
    j[empty] = c.first[empty]
    return j, np.where(active[c.r, j], 4, w)


def paid_request(a, cfg, models, invoke):
    """One block, two waves. The callback has no role in the allocation."""
    c = Context(a)
    blocks = [c.r]
    cap = cfg.cap * c.n
    if type(cfg.cap) is not int or cfg.cap < 0:
        raise ValueError("Invalid payment limit")
    key = cfg.initial.split("-")[0]
    opening = None if key.startswith("fixed") else estimate(c, key, models)
    w = initialize(c, cfg.initial, cfg.cap, blocks, opening)
    counter = np.zeros(c.n, "i")
    fees = counter.copy()
    waves = 0

    def buy(i, j, width):
        nonlocal waves
        if (
            waves >= 2
            or not (1 <= width.min() <= width.max() <= 4)
            or len(np.unique(i * c.m + j)) != len(i)
        ):
            raise ValueError("Bad purchase")
        price = c.costs[i, j, width - 1]
        if fees.sum() + price.sum() > cap:
            raise ArithmeticError("Would exceed allowance")
        reply, billed = invoke(i.copy(), j.copy(), width.copy())
        if (
            not np.array_equal(billed, price)
            or reply.shape != (len(i), 5)
            or not np.isfinite(reply).all()
            or np.any((reply[:, 0] < 0) | (reply[:, 0] >= reply[:, 1]))
        ):
            raise ValueError("Inconsistent observed result")
        waves += 1
        np.add.at(counter, i, 1)
        np.add.at(fees, i, price)
        return reply

    y = begin(c, w, buy)
    predicted = forecasts(c, cfg.task, w, y, models)
    active = select(c, cfg, w, predicted, blocks)
    read = np.full((*active.shape, 5), np.nan, "f")
    if active.any():
        i, j = np.nonzero(active)
        read[i, j] = buy(i, j, np.full(len(i), 4, "i"))
    seen = competition(c, w, y, active, read)
    rank, width = resolve(c, w, active, seen, cfg.rule)
    result = np.where(active[c.r, rank, None], read[c.r, rank], y)
    if not np.isfinite(result).all() or not np.array_equal(
        fees, c.front[c.r, w] + (active * c.full).sum(1)
    ):
        raise ArithmeticError("Incorrect paid record")
    return w, active, rank, width, result, counter, fees
