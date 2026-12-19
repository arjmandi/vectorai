"""Conditional value of evidence after a paid answer. Computation never sees a second reply."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .action_cost import BASE, indicators
from .allowance import SCALE, choose
from .native import extension
from .offer_groups import EXPECTED
from .opportunity import fees, signal
from .selective import proposed

ONE = [BASE.index((s, "fixed1")) for s in ("w64", "w96", "w128", "full")]


def strength(reply):
    r = np.asarray(reply, "d")
    if r.shape[-1] < 4 or not np.isfinite(r[..., 2:4]).all():
        raise ValueError("Check returned strength")
    return r[..., 2] - 0.5 * r[..., 3]


def direct(a):
    return indicators(a["prior"], a["head"], a["question"], a["lengths"])


@lru_cache(maxsize=12)
def templates(k=8, widths=4):
    if k not in (2, 4, 8) or not 1 <= widths <= 4:
        raise ValueError("Invalid backup menu")
    t = [np.zeros(k, "i")]
    names = ["stop"]
    # One challenger at any remaining rank, or prefixes of the other addresses.
    for j in range(1, k):
        for y in range(1, widths + 1):
            o = t[0].copy()
            o[j] = y
            t.append(o)
            names.append(f"r{j}.{y}")
    for depth in sorted({2, 3, k - 1}):
        if depth >= k:
            continue
        for y in range(1, widths + 1):
            o = t[0].copy()
            o[1 : depth + 1] = y
            t.append(o)
            names.append(f"p{depth}.{y}")
    return np.stack(t), tuple(names)


@dataclass
class Sequence:
    order: np.ndarray
    labels: tuple
    lead: np.ndarray
    index: np.ndarray
    plan: np.ndarray
    charges: np.ndarray
    prices: np.ndarray
    terms: np.ndarray
    mask: np.ndarray

    @classmethod
    def from_inputs(cls, a):
        p = np.asarray(a["prior"], "d")
        x = np.asarray(a["head"], "d")
        n, k = p.shape
        order = proposed(p, x, 2.0)[0]
        u = np.argsort(order, axis=1)
        v, labels = templates(k)
        plan = v[:, u].transpose(1, 0, 2).copy()
        cost = fees(a["lengths"], a["question"])
        index = np.arange(n)
        lead = order[:, 0]
        free = cost[index, lead]
        matrix = np.zeros(plan.shape[:2], "i")
        for j in range(k):
            table = np.column_stack([np.zeros(n, cost.dtype), cost[:, j]])
            matrix += table[index[:, None], plan[:, :, j]]
        marks = (np.arange(k) >= 3).astype(float) + (u >= 3).astype(float)
        return cls(
            order, labels, lead, index, plan, matrix, free, np.stack([p, x[:, :, 2]], 2), marks
        )

    def start(self, a, width, model=None):
        """For a variable first width, predict single-read gains. Do not select any secondary work."""
        if width in (1, 2, 3, 4):
            return np.full(len(self.index), width, "i")
        if width not in (88, 112, 144, 176, 208) or model is None:
            raise ValueError("Unknown first budget")
        x, f, *_ = direct(a)
        r = model.predict(x, f)[:, ONE]
        g = r[:, :, 0] + 0.25 * r[:, :, 1]
        z = np.rint((g - g[:, :1]) * SCALE).astype("i")
        fee = self.prices - self.prices[:, :1]
        rem = max(0, width * len(self.index) - int(self.prices[:, 0].sum()))
        return (1 + choose(z, fee, rem).actions).astype("i")

    def first(self, a, width, reply):
        w = np.asarray(width)
        if w.shape != self.lead.shape or w.dtype.kind not in "ui" or w.min() < 1 or w.max() > 4:
            raise ValueError("Wrong initial width")
        p = self.index, self.lead
        pair = np.stack([a["starts"][p], a["ends"][p]], 1)
        raw = np.asarray(reply, "d")
        if raw.ndim != 2 or len(raw) != len(p[0]) or raw.shape[1] < 5:
            raise ValueError("One initial answer required")
        return Observation(w, raw, signal(pair, raw), self.prices[self.index, w - 1])

    def rank(self, coefficient):
        if not np.isfinite(coefficient):
            raise ValueError("Invalid score")
        return self.terms[:, :, 0] + coefficient * self.terms[:, :, 1]

    def finish(self, first, action, new, coefficient):
        """Inputs are second widths by physical address and purchases only. Return one paid span."""
        t = np.asarray(action)
        if (
            t.shape != self.order.shape
            or t.dtype.kind not in "iu"
            or t.min() < 0
            or t.max() > 4
            or t[self.index, self.lead].any()
            or new.shape[:2] != t.shape
        ):
            raise ValueError("Invalid second stage")
        rank = self.rank(coefficient)
        z = np.full(t.shape, -np.inf)
        z[self.index, self.lead] = rank[self.index, self.lead] + 1.5 * strength(first.reply)
        i, j = np.nonzero(t)
        z[i, j] = rank[i, j] + 1.5 * strength(new[i, j])
        sel = z.argmax(1)
        width = np.where(sel == self.lead, first.width, t[self.index, sel])
        return sel, width

    def observed(self, first, replies, coefficient):
        """Evaluate every option after the experiment. Never used to place the order."""
        t = self.plan
        rank = self.rank(coefficient)
        check = rank[:, :, None] + 1.5 * strength(replies)
        best = np.full(t.shape[:2], -np.inf)
        name = np.zeros(best.shape, "i")
        width = name.copy()
        for j in range(t.shape[2]):
            selected = np.where(self.lead[:, None] == j, first.width[:, None], t[:, :, j])
            x = check[self.index[:, None], j, np.maximum(0, selected - 1)]
            change = (selected > 0) & (x > best)
            best = np.where(change, x, best)
            name = np.where(change, j, name)
            width = np.where(change, selected, width)
        return name, width


@dataclass
class Observation:
    width: np.ndarray
    reply: np.ndarray
    code: np.ndarray
    cost: np.ndarray


def update(schedule, first, law, correction=None):
    """Posterior after one measurement under the source-specific null model."""
    loc = schedule.index, schedule.lead
    ptr = (*loc, first.width - 1, first.code)
    p = law.prior[loc]
    positive = law.positive[ptr]
    c = p * positive / law.null[ptr]
    normal = (1 - p) + c
    if np.any(normal <= 0) or not np.isfinite(normal).all():
        raise ValueError("Impossible event")
    if correction is None:
        remain = law.prior / normal[:, None]
        hit = c / normal
        quality = (p * law.revised[ptr] / law.null[ptr]) / normal
    else:
        hit, conditional = np.asarray(correction, "d").T
        if (
            hit.shape != p.shape
            or p.max() >= 1
            or not np.isfinite(correction).all()
            or np.min(correction) < 0
            or np.max(correction) > 1
        ):
            raise ValueError("Invalid correction")
        remain = law.prior * ((1 - hit) / (1 - p))[:, None]
        quality = hit * conditional
    remain[loc] = 0.0
    return remain, hit, quality, normal


def subsequent(schedule, first, law, coefficient, correction=None):
    """Integrate all unrevealed answers against the same paid champion."""
    remain, hit, quality, _ = update(schedule, first, law, correction)
    loc = schedule.index, schedule.lead
    rank = schedule.rank(coefficient)
    base = np.zeros((*rank.shape, 3))
    base[:, :, 0] = -1.0e250
    base[loc] = np.stack([rank[loc] + 1.5 * strength(first.reply), quality, hit], 1)
    atom = atoms(rank, remain, law)
    return extension("offer_reward").moments(atom, base, schedule.plan, False)


def atoms(rank, p, law):
    shape = law.null.shape
    center = np.broadcast_to(rank[:, :, None, None] + 1.5 * EXPECTED, shape)
    mass = p[:, :, None, None]
    return np.stack([center, law.null, mass * law.revised, mass * law.positive], axis=-1)


def simultaneous(schedule, width, law, coefficient):
    """The matched non-reacting rule, with the same initial purchase and answer selector."""
    plan = schedule.plan.copy()
    plan[schedule.index, :, schedule.lead] = width[:, None]
    rank = schedule.rank(coefficient)
    atom = atoms(rank, law.prior, law)
    base = np.zeros((*rank.shape, 3))
    return extension("offer_reward").moments(atom, base, plan, True)


def summarize(schedule, expectation):
    plain = expectation.sum(2)
    extra = np.einsum("ni,nmij->nmj", schedule.mask, expectation)
    return np.concatenate([plain, extra], axis=-1)


def returns(components, weight, stress):
    if not (np.isfinite(weight) and np.isfinite(stress) and weight >= 0 and stress >= 0):
        raise ValueError("Check prices")
    z = components @ np.array([1.0, weight, stress, stress * weight])
    g = np.rint((z - z[:, :1]) * 65536.0)
    if not np.isfinite(g).all() or abs(g).max() > 2**25:
        raise ValueError("Return out of range")
    return g.astype("i")


def settle(fees, values, cap, first):
    left = cap * len(fees) - int(first.cost.sum())
    if left < 0:
        raise ValueError("Initial width exceeds contract")
    return choose(values, fees, left)
