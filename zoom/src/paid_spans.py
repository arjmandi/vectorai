"""Place binding orders for live answer spans. Only the callback has a reader or cached replies."""

from dataclasses import dataclass

import numpy as np

from .action_cost import BASE, indicators
from .allowance import OPTIONS, SCALE, choose, gains, units
from .offer import Menu
from .offer_groups import bid, components, pricing
from .opportunity import fees, signal
from .opportunity_net import distribution
from .second_offer import Sequence
from .second_plan import first_width, second_order

WIDTHS = ("w64", "w96", "w128", "full")
DEPTH = np.array([0] + [int(BASE[j][1][-1]) for j in OPTIONS[1:]], "i")
WIDTH = np.array([0] + [1 + WIDTHS.index(BASE[j][0]) for j in OPTIONS[1:]], "i")


def visible(q, docs, ids, prior, x):
    """Build the same question-side features as training from the purchased index alone."""
    p = docs.ptr[ids]
    a = p + x[:, :, 0].astype(int)
    b = p + x[:, :, 1].astype(int) - 1
    if np.any((a < p) | (b < a) | (b >= docs.ptr[ids + 1])):
        raise ValueError("Invalid pointer coordinates")
    return dict(
        prior=prior,
        head=x,
        lengths=docs.length[ids],
        question=q.length,
        lead=q.token[q.ptr[:-1]],
        initial=docs.token[a],
        last=docs.token[b],
        starts=docs.spans[a, 0],
        ends=docs.spans[b, 1],
    )


@dataclass
class Answers:
    rank: np.ndarray
    paid: np.ndarray
    left: np.ndarray
    right: np.ndarray
    visits: np.ndarray
    tokens: np.ndarray
    rounds: int
    second: np.ndarray


class Ledger:
    """One charge per requested width. A return cannot revisit the same passage."""

    def __init__(self, a, cap, read):
        self.rows = np.arange(len(a["prior"]))
        self.price = fees(a["lengths"], a["question"])
        self.budget = cap * len(self.rows)
        self.order = np.zeros(self.price.shape[:2], "i")
        self.reply = np.full(self.order.shape + (5,), np.nan)
        self.tokens = np.zeros(len(self.rows), int)
        self.rounds = 0
        self.second = np.zeros(len(self.rows), int)
        self.read = read

    def purchase(self, tasks):
        t = np.asarray(tasks)
        if (
            t.shape != self.order.shape
            or t.dtype.kind not in "iu"
            or t.min() < 0
            or t.max() > self.price.shape[-1]
            or np.any((t > 0) & (self.order > 0))
        ):
            raise ValueError("Malformed order or repeated address")
        i, j = np.nonzero(t)
        if not len(i):
            return
        w = t[i, j]
        expected = self.price[i, j, w - 1]
        if expected.sum() + self.tokens.sum() > self.budget:
            raise ArithmeticError("Unfunded read")
        y, cost = self.read(i, j, w)
        if (
            y.shape != (len(i), 5)
            or not np.isfinite(y).all()
            or np.any(y[:, 1] <= y[:, 0])
            or (y[:, 0] < 0).any()
            or not np.array_equal(cost, expected)
        ):
            raise ArithmeticError("Reader returned invalid quotations or an unsupported invoice")
        self.order[i, j] = w
        self.reply[i, j] = y
        np.add.at(self.tokens, i, cost)
        if self.rounds:
            np.add.at(self.second, i, 1)
        self.rounds += 1

    def finish(self, a, j, w):
        i = self.rows
        if (
            j.shape != i.shape
            or w.shape != i.shape
            or j.dtype.kind not in "iu"
            or w.dtype.kind not in "iu"
            or j.min() < 0
            or j.max() >= self.order.shape[1]
            or np.any((w != 0) & (self.order[i, j] != w))
        ):
            raise ArithmeticError("Attempt to select an unpurchased answer")
        left = np.where(w, self.reply[i, j, 0], a["starts"][i, j]).astype(int)
        right = np.where(w, self.reply[i, j, 1], a["ends"][i, j]).astype(int)
        return Answers(
            j, w, left, right, (self.order > 0).sum(1), self.tokens, self.rounds, self.second
        )


def single(a, model, cfg):
    z, cost, top, _, order, _ = indicators(a["prior"], a["head"], a["question"], a["lengths"])
    g = gains(model.predict(z, cost), cfg["weight"])
    chosen = choose(g, units(cost), len(z) * cfg["cap"], cfg.get("mode", "core")).actions
    inverse = np.argsort(order, axis=1)
    t = np.where(inverse < DEPTH[chosen, None], WIDTH[chosen, None], 0)
    return t, top


def ordinary(a, settings, model, ledger):
    t, top = single(a, model["single"], settings)
    ledger.purchase(t)
    earlier = a["prior"] + 2.0 * a["head"][:, :, 2]
    strength = ledger.reply[:, :, 2] - 0.5 * ledger.reply[:, :, 3]
    scores = np.where(t > 0, earlier + 1.5 * strength, -np.inf)
    # Use the original first-in-order tie rule.
    order = np.argsort(-earlier, 1, kind="stable")
    answer = np.take_along_axis(scores, order, 1).argmax(1)
    j = np.where(t.any(1), order[ledger.rows, answer], top)
    return ledger.finish(a, j, t[ledger.rows, j])


def second(a, op, model, ledger):
    s = Sequence.from_inputs(a)
    w = first_width(s, a, op["start"], op["cap"], [s.index], model["single"])
    tasks = np.zeros_like(ledger.order)
    tasks[s.index, s.lead] = w
    ledger.purchase(tasks)
    first = s.first(a, w, ledger.reply[s.index, s.lead])
    next_order = second_order(s, a, first, model, op)
    ledger.purchase(next_order.tasks)
    if not np.array_equal(next_order.tokens, ledger.tokens):
        raise ArithmeticError("Inconsistent two-stage invoice")
    j, accepted = s.finish(first, next_order.tasks, ledger.reply, op["coefficient"])
    return ledger.finish(a, j, accepted)


def inspect(a, op, model, ledger):
    x = a["prior"] + 2 * a["head"][:, :, 2]
    k = x.shape[1]
    direct = op["strategy"] == "value"
    law = distribution(model["net"], a, k, op.get("starter", "fit"))
    m = Menu.from_order(x, ledger.price)
    if direct:
        if op["method"] == "tree":
            p = model["tree"][k].predict(a, m)
            estimate = p[:, :, 0] + op["weight"] * p[:, :, 1]
        elif op["method"] in ("law", "forced"):
            estimate = m.estimate(law, op["weight"], op["force"])
        else:
            raise ValueError("Unexpected value forecast")
        value = np.rint((estimate - estimate[:, :1]) * SCALE).astype("i")
    else:
        eta = op["eta"]
        r = pricing(a, m, law, op["method"], eta if op["method"] == "tilt" else 0)
        parts = components(m, r.moments(m.plan))
        value = bid(m, parts, op["method"], op["weight"], eta)
    got = choose(value, m.cost, ledger.budget).actions
    ledger.purchase(m.plan[ledger.rows, got])
    y = ledger.reply
    i, j = np.nonzero(ledger.order)
    code = np.full_like(ledger.order, -1)
    code[i, j] = signal(np.column_stack([a["starts"][i, j], a["ends"][i, j]]), y[i, j])
    if direct:
        result = law.decide(ledger.order, code, op["judge"], op["force"])
    else:
        result = r.serve(ledger.order, code, y)
    return ledger.finish(a, *result)


def process(a, op, model, read):
    ledger = Ledger(a, op["cap"], read)
    name = op.get("strategy", "single")
    if name == "single":
        return ordinary(a, op, model, ledger)
    if name == "return":
        return second(a, op, model, ledger)
    if name not in ("value", "risk"):
        raise ValueError("Unknown purchase type")
    return inspect(a, op, model, ledger)
