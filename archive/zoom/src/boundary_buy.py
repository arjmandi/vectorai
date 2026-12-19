"""Choose which paragraph identities to inspect before seeing evidence scores."""

from dataclasses import dataclass

import numpy as np

from .edition_review import DEPTHS, Study
from .edition_spend import CHUNK
from .native import extension
from .offer_sets import expected
from .review_spend import SCALE

PLANS = ("prefix", "gain", "price", "outside", "long", "edge", "short", "count", "cheap")
PREFER = ("prefix", "gain", "price", "long", "edge")
DUTIES = ("all", "address", "large", "reading", "add")


def single(logits, negative, positive, cost, small=8, large=32, scale=1024.0):
    a = np.asarray(logits, "d")
    p, q = np.asarray(negative, "d"), np.asarray(positive, "d")
    if (
        a.ndim != 2
        or not a.size
        or not np.isfinite(a).all()
        or p.ndim != 3
        or p.shape != q.shape
        or not np.isfinite(p + q).all()
        or np.shape(cost) != a.shape
    ):
        raise ValueError("Check outcomes and strengths")
    result = extension("marginal_sets").effect(
        a - a.max(axis=1, keepdims=True), p, q, cost, small, large, scale
    )
    if not np.isfinite(result).all() or result.min() < 0 or result.max() > 1.0 + 1.0e-9:
        raise ArithmeticError("Invalid change")
    return result


def gather(a, order):
    return a[np.arange(len(order))[:, None], order]


def deals(values, fees, cap):
    a, w = np.asarray(values, "d"), np.asarray(fees)
    if (
        not a.size
        or w.shape != a.shape
        or w.dtype.kind not in "iu"
        or not np.isfinite(a).all()
        or w.min() < 0
        or w.max() > 2000001
        or abs(a).max() > 1000
        or not isinstance(cap, (np.integer, int))
        or not 0 <= cap <= 2_000_000
    ):
        raise ValueError("Check portfolio")
    z = np.rint(a * SCALE).astype("i")
    action, bill, score, states, updates = extension("list_trade").trade(z, w.astype("i"), int(cap))
    ix = np.arange(len(a)), action
    if w[ix].sum() != bill or z[ix].sum() != score or bill > cap:
        raise ArithmeticError("Planner returned an inconsistent invoice")
    return action, bill, score, states, updates


def alternatives(s, g):
    f = s.tokens.astype("d")
    a, b, c = g.transpose(2, 0, 1)
    h = a + b + c
    ranks = np.arange(64) + 0.5
    boundary = np.minimum(abs(ranks - 8), abs(ranks - 32))
    priorities = {
        "prefix": np.broadcast_to(-ranks, a.shape),
        "gain": h,
        "price": h / f,
        "outside": (a + b + c) * (1.0 + 2.0 * (ranks >= 32)) / f,
        "long": (a + 5 * b + c) / f,
        "edge": np.broadcast_to(-boundary, a.shape),
        "short": (3.0 * a + b + 2.0 * c) / f,
        "count": (a + b) / f,
        "cheap": -f,
    }
    return {k: np.argsort(-v, axis=1, kind="stable") for k, v in priorities.items()}


def shifted(s, order):
    t = gather(s.tokens, order)
    return Study(s.prior, s.words, gather(s.positions, order), t)


@dataclass
class Proposal:
    order: np.ndarray
    gain: np.ndarray
    sum: np.ndarray
    fees: np.ndarray

    def value(self, duty):
        if duty not in DUTIES:
            raise ValueError("Unknown combination of targets")
        if duty == "add":
            return self.sum
        coeff = {
            "all": [1.0, 1.0, 1.0],
            "address": [1.0, 1.0, 0.0],
            "large": [1.0, 3.0, 1.0],
            "reading": [1.0, 1.0, 3.0],
        }
        return self.gain @ np.asarray(coeff[duty]) / 3.0


@dataclass
class Request:
    order: np.ndarray
    width: np.ndarray
    selected: np.ndarray
    charge: np.ndarray
    blocks: list

    def unfold(self, s, reply):
        return shifted(s, self.order), gather(reply, self.order)

    def shown(self):
        inv = np.argsort(self.order, axis=1)
        return inv < self.width[:, None]


def prepare(s, law, size=8, names=PLANS):
    if not names or not set(names).issubset(PLANS):
        raise ValueError("Check portfolio")
    a, w = s.ordered()
    p, q = law.signal(a[:, :64], size)
    z = law.base(a)
    g = single(z, p, q, w) @ law.rates
    orders = alternatives(s, g)
    proposals = {}
    for name in names:
        o = orders[name]
        r = np.column_stack(
            [o, np.broadcast_to(np.arange(64, z.shape[1]), (len(z), z.shape[1] - 64))]
        )
        v = expected(gather(z, r), gather(p, o), gather(q, o), gather(w, r), DEPTHS) @ law.rates
        if np.diff(v, axis=1).min() < -1.0e-9:
            raise ArithmeticError("Lost expected accuracy after adding an optional check")
        additive = np.pad(gather(g.mean(-1), o).cumsum(1), ((0, 0), (1, 0)))[:, DEPTHS]
        proposals[name] = Proposal(o, v - v[:, :1], additive, shifted(s, o).fees)
    return proposals


def execute(s, proposals, names, duty, anchor, number=False):
    if (
        not names
        or not set(names).issubset(proposals)
        or anchor not in DEPTHS[1:]
        or number
        and len(names) != 1
    ):
        raise ValueError("Check purchase plan")
    k = int(np.flatnonzero(DEPTHS == anchor)[0])
    rows = np.arange(len(s.prior))
    width = len(DEPTHS)
    if number:
        a = proposals[names[0]]
        return Request(
            a.order, np.full(len(rows), anchor, "i"), np.zeros(len(rows), "i"), a.fees[:, k], []
        )
    v = np.hstack([proposals[name].value(duty) for name in names])
    f = np.hstack([proposals[name].fees for name in names])
    tags = np.stack([proposals[name].order for name in names], axis=1)
    cover = s.fees[:, k]
    action = np.zeros(len(rows), "i")
    log = []
    for j in range(0, len(rows), CHUNK):
        part = slice(j, j + CHUNK)
        cap = int(cover[part].sum())
        a, bill, score, states, updates = deals(v[part], f[part], cap)
        log.append(
            dict(
                start=j,
                questions=len(a),
                cap=cap,
                bill=bill,
                score=score,
                states=states,
                updates=updates,
            )
        )
        action[part] = a
    which = action // width
    out = Request(tags[rows, which], DEPTHS[action % width], which, f[rows, action], log)
    if not np.array_equal((s.tokens * out.shown()).sum(1), out.charge):
        raise ArithmeticError("Invoice does not match exact addresses")
    return out
