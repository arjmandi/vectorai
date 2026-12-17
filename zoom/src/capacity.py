"""Causal queues of eight-stage queries with guaranteed spending and bounded parallel steps."""

from dataclasses import dataclass

import numpy as np

from .beacon import require
from .beacon_field import POWERS, SIZE
from .dividend import loss, separate
from .fusion import Decision
from .overtake import PREMIUMS, strength
from .tilt import weights
from .trail import verify_trace
from .verdict_policy import Answer

# Suffix -> (weight on second log odds, locator correction, retrieval correction)
EXTRA = {
    "protected": (3, 11, 1.5),
    "nine": (3, 9, 1.5),
    "thirteen": (3, 13, 1.5),
    "locator": (3, 11, 0),
    "half": (1.5, 6, 1.5),
    "ranks": (0, 11, 1.5),
}
VOTES = (*EXTRA, "original", "accord")
MIX = (0.8, 1.0, 1.25)
ROUTES = {
    "primary": ("blend", 1.0),
    "gain": ("gain", 1.0),
    "first": ("first", 1.0),
    "small": ("small", 1.0),
    "local": ("local", 1.0),
    "lower": ("blend", 0.8),
    "higher": ("blend", 1.25),
}
CONTROL = {
    f"capacity_at_{u}_{v}_{name}_{k}": (u, v, name, k)
    for u, v in PREMIUMS
    for name in EXTRA
    for k in range(1, 9)
}
BUDGETS = (16, 15, 14, 12, 8)
SIZES = (1, 16, 128, 1024)
STUDIES = {
    **{f"queue_{k}": (k, 16, 0) for k in ROUTES},
    **{f"budget_{k}": ("primary", k, 0) for k in BUDGETS[1:]},
    **{f"group_{k}": ("primary", 16, k) for k in SIZES},
}
TRIALS = {
    **{k: (k, "protected") for k in STUDIES},
    **{f"terminal_{k}": ("queue_primary", k) for k in VOTES[1:]},
}
PRIMARY = "queue_primary"
NAMES = tuple(TRIALS)
MAIN = tuple(k for k, (run, _) in TRIALS.items() if not STUDIES[run][2])


def opening(p, w, j, predictions):
    away, here = separate(p, w, j)
    g = loss(predictions, "hybrid")
    s = loss(predictions, "short")
    local = here * np.sqrt(s * g)
    other = 0.2 * (1.0 - p[np.arange(len(j)), j])
    result = dict(
        blend=other + local,
        gain=other + here * g,
        first=away + here * g,
        small=0.03 * away + here * g,
        local=local,
    )
    require(
        all(
            t.shape == (len(j),) and np.isfinite(t).all() and (t > 0).all() for t in result.values()
        ),
        "Expected positive opening",
    )
    return result


def proposals(reader, call):
    i = np.arange(reader.n)
    j = reader.p.argmax(1)
    w = weights(reader.locator, 2, 8)
    packet = call(i, j)
    x = reader.context.inputs(i, j, packet)
    forecast = reader.forecasts["equilibrium"].predict(x)
    return j, opening(reader.p, w, j, forecast)


@dataclass(frozen=True)
class Batches:
    group: np.ndarray
    limits: np.ndarray

    @classmethod
    def make(cls, n, budget=16, size=0):
        require(
            type(n) is int
            and n > 0
            and type(size) is int
            and size >= 0
            and type(budget) is int
            and 0 <= budget <= 16,
            "Invalid queue contract",
        )
        groups = np.arange(n) // (size or n)
        return cls(groups, np.bincount(groups) * budget // 16)

    def advance(self, rank, length, left, parallel):
        """One guaranteed event per chosen chain without looking at its unreleased suffix."""
        who = np.flatnonzero((left[self.group] > 0) & (length < 8))
        if not len(who):
            return who
        order = np.lexsort((who, -rank[who], self.group[who]))
        i = who[order]
        group = self.group[i]
        changes = np.r_[True, group[1:] != group[:-1]]
        if not parallel:
            return np.sort(i[changes])
        weight = 8 - length[i].astype(np.int64)
        prior = np.cumsum(weight) - weight
        spent = prior - np.maximum.accumulate(np.where(changes, prior, 0))
        return np.sort(i[spent < left[group]])

    def verify(self, mask):
        billed = np.bincount(self.group, weights=SIZE[mask])
        require(np.array_equal(billed, self.limits), "Incorrect spending in a queue")


class Meter:
    """A question may pause and resume, never repeat a charge or receive an unpaid answer."""

    def __init__(self, raw):
        require(raw.ndim == 3 and raw.shape[1:] == (8, 7), "Bad archive")
        self.__raw = raw
        n = len(raw)
        self.mask = np.zeros(n, np.uint8)
        self.trace = np.zeros(n, np.uint32)
        self.billed = np.zeros(n)
        self.rounds = []

    def __call__(self, i, j):
        require(
            i.ndim == 1
            and i.shape == j.shape
            and i.dtype.kind in "iu"
            and j.dtype.kind in "iu"
            and len(i) > 0
            and i.min() >= 0
            and i.max() < len(self.mask)
            and (i[1:] > i[:-1]).all()
            and j.min() >= 0
            and j.max() < 8
            and not np.any(self.mask[i] & POWERS[j]),
            "Duplicate or invalid release",
        )
        t = self.__raw[i, j].copy()
        require(np.isfinite(t).all() and np.all(t[:, 6] > 0), "Unpriced reply")
        self.trace[i] |= (j.astype(np.uint32) + 1) << (4 * SIZE[self.mask[i]].astype(np.uint32))
        self.mask[i] |= POWERS[j].astype(np.uint8)
        self.billed[i] += t[:, 6]
        self.rounds.append(len(i))
        return t

    def confirm(self, act):
        verify_trace(self.trace, self.mask)
        require(
            np.array_equal(self.mask, act.mask)
            and np.array_equal(self.trace, act.trace)
            and np.array_equal(self.billed, act.billed)
            and sum(self.rounds) == SIZE[act.mask].sum(),
            "Released calls and receipt differ",
        )


def vote(k, score, odds, hard, late, w):
    if k == "original":
        return score + 2 * np.log(w)
    if k == "accord":
        return score + 3 * np.log(w) + 3 * odds
    alpha, h, penalty = EXTRA[k]
    return score + alpha * odds + h * hard + penalty * late


def to_odds(q):
    from scipy.special import logit

    require(np.all((q > 0) & (q < 1)), "No finite posterior")
    return logit(q)


def output(base, act, pointer, marks, odds, w, names):
    mask = act.mask
    seen = (mask[:, None] & POWERS) > 0
    require(
        np.array_equal(np.isfinite(marks), seen) and np.array_equal(np.isfinite(odds), seen),
        "Scores on unacquired records",
    )
    hard = np.argsort(base.locator, axis=1) >= 3
    late = np.arange(8) >= 3
    answers = {}
    for key in names:
        z = vote(key, marks, odds, hard, late, w)
        chosen = np.where(seen, z, -np.inf).argmax(1)
        code = np.where(mask == 0, 2 * pointer, 2 * chosen + 1).astype(np.uint8)
        answers[key] = Answer(act, code).checked(base.y)
    return answers


def run(base, request, pointer, first, route, batches, names=VOTES, parallel=True):
    """Serve the queue with only a callback to the paid side."""
    n = base.n
    require(
        route in ROUTES
        and pointer.shape == first.shape == batches.group.shape == (n,)
        and np.array_equal(pointer, base.p.argmax(1))
        and np.isfinite(first).all()
        and (first > 0).all()
        and len(names) == len(set(names)) > 0
        and set(names) <= set(VOTES),
        "Bad queue",
    )
    ratio = ROUTES[route][1]
    w = weights(base.locator, 2, 8)
    bonus = 2 * np.log(w)
    choice = (base.p * w).argmax(1)
    rank = first.copy()
    left = batches.limits.copy()
    mask = np.zeros(n, np.uint8)
    trace = np.zeros(n, np.uint32)
    billed = np.zeros(n)
    paid = np.zeros((n, 8))
    score = np.full((n, 8), -np.inf)
    marks = np.full((n, 8), np.nan)
    odds = np.full((n, 8), np.nan)
    while np.any(left):
        i = batches.advance(rank, SIZE[mask], left, parallel)
        require(len(i) > 0 and (rank[i] > 0).all(), "Stalled or nonpositive call")
        j = choice[i]
        packet = request(i, j)
        require(
            packet.shape == (len(i), 7)
            and np.isfinite(packet).all()
            and np.array_equal(packet[:, 6], base.cost[i, j])
            and not (mask[i] & POWERS[j]).any(),
            "Unpaid or repeated observation",
        )
        trace[i] |= (j.astype(np.uint32) + 1) << (4 * SIZE[mask[i]].astype(np.uint32))
        mask[i] |= POWERS[j].astype(np.uint8)
        billed[i] += packet[:, 6]
        left -= np.bincount(batches.group[i], minlength=len(left))
        require((left >= 0).all(), "Parallel issue exceeded allowance")
        marks[i, j] = base.prior[i, j] + 1.5 * strength(packet)
        odds[i, j] = to_odds(base.x.weak.after(i, j, packet))
        score[i, j] = marks[i, j] + bonus[i, j]
        still = (left[batches.group[i]] > 0) & (mask[i] != 255)
        if not still.any():
            continue
        a, b = i[still], j[still]
        q = base.x.after(a, b, packet[still])
        require(np.all((q > 0) & (q < 1)), "Changed posterior")
        paid[a, b] = (1 - base.p[a, b]) * q / (1 - q)
        bid = base.bids("trade", a, w, paid[a], None, score[a], bonus)
        choice[a] = bid.argmax(1)
        rank[a] = np.minimum(rank[a], ratio * bid.max(1))
    batches.verify(mask)
    return output(base, Decision(mask, trace, billed), pointer, marks, odds, w, names)


def fixed(base, u, v, request):
    """Commit each fixed prefix before requesting the next response."""
    w = weights(base.locator, u, v)
    order = np.argsort(-base.p * w, axis=1, kind="stable")
    hard = np.argsort(base.locator, axis=1) >= 3
    i = np.arange(base.n)
    top = np.full((len(EXTRA), base.n), -np.inf)
    winner = np.full((len(EXTRA), base.n), 8)
    for depth, j in enumerate(order.T, 1):
        packet = request(i, j)
        require(np.array_equal(packet[:, 6], base.cost[i, j]), "Changed fixed fee")
        value = base.prior[i, j] + 1.5 * strength(packet)
        opinion = to_odds(base.x.weak.after(i, j, packet))
        scores = np.stack([vote(k, value, opinion, hard[i, j], j >= 3, w[i, j]) for k in EXTRA])
        take = (scores > top) | ((scores == top) & (j < winner))
        winner = np.where(take, j, winner)
        top = np.maximum(top, scores)
        for k, r in zip(EXTRA, winner, strict=True):
            yield f"capacity_at_{u}_{v}_{k}_{depth}", (2 * r + 1).astype(np.uint8)
