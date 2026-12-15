"""Choose an address depth before observing any span, then verify only purchased locations."""

from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

from .action_cost import indicators
from .allowance import SCALE, choose, gains
from .opportunity import fees
from .paid_spans import DEPTH, WIDTH, Ledger


def passages(prior, length, question):
    p = np.asarray(prior, "d")
    d = np.asarray(length)
    q = np.asarray(question)
    if (
        p.ndim != 2
        or len(p) == 0
        or p.shape[1] != 8
        or d.shape != p.shape
        or q.shape != (len(p),)
        or np.any(np.diff(p, axis=1) > 1.0e-6)
        or not np.isfinite(p).all()
        or d.dtype.kind not in "iu"
        or q.dtype.kind not in "iu"
        or d.min() < 1
        or q.min() < 1
    ):
        raise ValueError("Check ordered prior and source lengths")
    rank = np.broadcast_to(np.arange(8), p.shape)
    gap = p[:, :1] - p
    log_length = np.log(d / 144.0)
    r = np.log(q[:, None] / 13.0)
    z = p - p.mean(1, keepdims=True)
    margin = p[:, :1] - p[:, 1:2]
    items = (
        1.0,
        p / 3,
        gap / 4,
        np.log1p(rank),
        rank == 0,
        rank == 1,
        rank == 2,
        p[:, 0:1] / 4,
        margin / 4,
        gap.clip(1, 6) / 4,
        log_length,
        r,
        z / 4,
        p.clip(-4, 1) / 4,
        log_length * p / 3,
        r * p / 4,
        softmax(p, axis=1),
        softmax(p * 0.5, axis=1),
        margin * (rank == 0) / 4,
    )
    return np.stack(np.broadcast_arrays(*items), 2)


def distribution(features, coefficients):
    x = features @ coefficients
    return softmax(np.column_stack([x, np.zeros(len(x))]), axis=1)


def removal(weights, steps=0):
    """Evolve conditional survival along a unit cell for each successive scan."""
    p = np.asarray(weights, "d")
    if (
        p.ndim != 2
        or p.shape[1] != 9
        or (p < 0).any()
        or not np.allclose(p.sum(1), 1.0, atol=1e-10, rtol=0.0)
    ):
        raise ValueError("Expected eight probabilities and outside mass")
    if type(steps) is not int or steps < 0:
        raise ValueError("Check number of steps")
    tail = p[:, ::-1].cumsum(1)[:, ::-1]
    rate = np.divide(
        p[:, :-1], tail[:, 1:], out=np.full_like(p[:, :-1], np.inf), where=tail[:, 1:] > 0
    )
    z = np.log1p(rate)
    if steps:
        keep = np.maximum(0.0, 1.0 - z / steps) ** steps
    else:
        keep = np.exp(-z)
    return 1.0 - np.cumprod(keep, axis=1)


@dataclass(frozen=True)
class Prefix:
    kind: str
    amount: float
    source: str = "cal"
    steps: int = 0

    def __post_init__(self):
        if (
            self.kind not in ("fixed", "gap", "buffer", "mass", "price", "locations", "tokens")
            or not np.isfinite(self.amount)
            or self.amount < 0
            or self.source not in ("cal", "prior", "broad")
            or type(self.steps) is not int
            or self.steps < 0
            or self.kind == "fixed"
            and self.amount not in range(1, 9)
            or self.kind in ("gap", "buffer")
            and self.amount not in range(8)
            or self.kind in ("locations", "tokens")
            and not 1 <= self.amount <= 8
            or self.kind == "mass"
            and not self.amount <= 1
        ):
            raise ValueError("Invalid address menu")

    def get(self, prior, length, question, coef):
        p = np.asarray(prior, "d")
        x = passages(p, length, question)
        n = len(p)
        if self.kind == "fixed":
            return np.full(n, int(self.amount), "i")
        if self.kind in ("gap", "buffer"):
            count = 7 if self.kind == "buffer" else 8
            gap = -np.diff(p[:, :count], axis=1)
            return np.minimum(8, gap.argmax(1) + 1 + int(self.amount)).astype("i")
        if self.source == "cal":
            law = distribution(x, coef)
        else:
            t = 1 if self.source == "prior" else 0.5
            law = np.column_stack([softmax(p * t, axis=1), np.zeros(n)])
        v = removal(law, self.steps) if self.steps else law[:, :8].cumsum(1)
        if self.kind == "mass":
            return np.minimum(8, 1 + (v < self.amount * v[:, 7:8]).sum(1)).astype("i")
        if self.kind == "price":
            return (1 + (v - self.amount * np.arange(8)[None, :]).argmax(1)).astype("i")
        if self.kind == "locations":
            cost = np.broadcast_to(np.arange(8), p.shape)
            cap = int(n * (self.amount - 1) + 1e-9)
        else:
            cost = np.asarray(length, dtype="i").cumsum(1)
            cost -= cost[:, :1].copy()
            cap = int(n * (self.amount - 1) * 160 + 1e-9)
        value = np.rint((v - v[:, :1]) * SCALE).astype("i")
        choice = choose(value, cost, cap)
        return (choice.actions + 1).astype("i")


def blanket(length):
    length = np.asarray(length)
    middle = np.maximum(0, (length - 3) // 2)
    return np.stack(
        np.broadcast_arrays(middle, np.minimum(length, middle + 3), -1.6, -6.0, 0.6, -4.0), -1
    )


def fields(prior, head, d, q, depth):
    """Mask every missing value before computing any features for another decision."""
    p = np.asarray(prior, "d")
    count = np.asarray(depth)
    if (
        count.dtype.kind not in "iu"
        or count.shape != (len(p),)
        or count.min() < 1
        or count.max() > 8
        or head.shape != (*p.shape, 6)
    ):
        raise ValueError("Invalid purchase mask")
    opened = np.arange(8)[None, :] < count[:, None]
    x = np.where(opened[:, :, None], head, blanket(d))
    z, cost, _, _, _, _ = indicators(p, x, q, d)
    terms = p + 2 * x[:, :, 2]
    a = np.where(opened, terms, -np.inf)
    order = np.argsort(-a, axis=1, kind="stable")
    top = np.where(opened, terms + 0.15 * x[:, :, 3], -np.inf).argmax(1)
    if np.any(top >= count):
        raise ArithmeticError("An absent pointer cannot be returned")
    index = np.arange(len(p))[:, None]
    prices = fees(d, q)[index, order].cumsum(1)
    charges = prices[:, np.maximum(0, DEPTH - 1), np.maximum(0, WIDTH - 1)]
    charges[:, 0] = 0
    return z, cost, order, top, charges.astype("i")


def training(z, p, d, q, depth):
    return np.column_stack([z, p, d, q, depth]).astype("f")


def predict(a, count, style, models):
    p, d, q = a["prior"], a["lengths"], a["question"]
    z, cost, order, top, charges = fields(p, a["head"], d, q, count)
    if style == "reuse":
        forecast = models["single"].predict(z, cost)
        value = np.stack([gains(forecast, w) for w in (0.0, 1.0)], -1)
        value[:, :, 1] -= value[:, :, 0]
    elif style == "fit":
        y = training(z, p, d, q, count)
        delta = np.asarray(models["scan"].predict(y, thread_count=1)).reshape(len(p), -1, 2)
        value = np.pad(np.rint(SCALE * delta.clip(-1.0, 1.0)).astype("i"), ((0, 0), (1, 0), (0, 0)))
    else:
        raise ValueError("Unrecognized verification price")
    return order, top, charges, value


def allocation(v, count, weight):
    values = np.rint(v[:, :, 0] + weight * v[:, :, 1]).astype("i")
    return np.where(DEPTH[None, :] <= count[:, None], values, -SCALE * 4)


def work(order, id):
    position = np.argsort(order, axis=1)
    return np.where(position < DEPTH[id, None], WIDTH[id, None], 0)


def resolve(a, count, config, model, reader):
    order, top, fees_, value = predict(a, count, config["style"], model)
    gain = allocation(value, count, config["weight"])
    budget = config["cap"] * len(order)
    idx = choose(gain, fees_, budget).actions
    tasks = work(order, idx)
    if np.any((tasks > 0) & (np.arange(8)[None, :] >= count[:, None])):
        raise ArithmeticError("Missing address in read plan")
    ledger = Ledger(a, config["cap"], reader)
    ledger.purchase(tasks)
    s = ledger.reply[:, :, 2] - 0.5 * ledger.reply[:, :, 3]
    b = a["prior"] + 2 * a["head"][:, :, 2]
    score = np.where(tasks > 0, b + 1.5 * s, -np.inf)
    rows = ledger.rows
    best = score[rows[:, None], order].argmax(1)
    which = np.where(idx > 0, order[rows, best], top)
    if np.any(which >= count):
        raise ArithmeticError("No visible forecast for this choice")
    return ledger.finish(a, which, tasks[rows, which])
