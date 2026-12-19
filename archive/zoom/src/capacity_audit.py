"""Independent offline reconstruction of attainable prefixes for uncertainty calculations."""

import numpy as np

from .beacon import require, strength
from .beacon_field import POWERS
from .capacity import ROUTES, VOTES, to_odds, vote
from .chime_fit import positions
from .fusion import Decision
from .overtake_grid import Paths
from .rescue_policy import winners
from .tilt import weights
from .verdict_policy import Answer


def priorities(first, bids, route):
    require(
        first.shape == (len(bids),)
        and bids.shape == (len(first), 8)
        and np.isfinite(first).all()
        and (first > 0).all()
        and np.isfinite(bids[:, 1:]).all(),
        "Invalid priority path",
    )
    t = bids.astype(float) * ROUTES[route][1]
    t[:, 0] = first
    return np.minimum.accumulate(t, axis=1)


def sort_events(rank, batches):
    """Stable ties by question, then depth. No future event can precede its own predecessor."""
    n = len(rank)
    require(
        rank.shape == (n, 8)
        and np.isfinite(rank).all()
        and batches.group.shape == (n,)
        and (np.diff(rank, axis=1) <= 0).all(),
        "Not a chain",
    )
    group = np.repeat(batches.group, 8)
    order = np.lexsort((-rank.ravel(), group))
    label = group[order]
    start = np.r_[True, label[1:] != label[:-1]]
    position = np.arange(len(order))
    offset = position - np.maximum.accumulate(np.where(start, position, 0))
    keep = order[offset < batches.limits[label]]
    count = np.bincount(keep // 8, minlength=n)
    require(
        (rank.ravel()[keep] > 0).all()
        and np.array_equal(np.sort(keep), np.flatnonzero((np.arange(8) < count[:, None]).ravel())),
        "Nonpositive or infeasible prefix",
    )
    return order, count


def action(order, depth, costs):
    n = len(order)
    keep = np.arange(8)[None, :] < depth[:, None]
    mask = np.sum(POWERS[order] * keep, axis=1).astype(np.uint8)
    trace = np.sum(
        ((order.astype(np.uint32) + 1) * keep) << (4 * np.arange(8, dtype=np.uint32)), axis=1
    )
    price = (np.take_along_axis(costs, order, axis=1) * keep).sum(1)
    require(mask.shape == depth.shape == (n,), "Depth mismatch")
    return Decision(mask, trace.astype(np.uint32), price)


def choices(scores, order, pointer):
    paid = 2 * winners(scores, order) + 1
    return np.column_stack((2 * pointer, paid)).astype(np.uint8)


class Audit:
    def __init__(self, base, raw):
        self.base = base
        self.n = base.n
        self.pointer = base.p.argmax(1)
        self.old = strength(base.y, raw)
        self.hard = np.argsort(base.locator, axis=1) >= 3
        self.late = np.arange(8) >= 3
        self.odds = to_odds(base.x.weak.after(*positions(base.y), raw.reshape(-1, 7))).reshape(
            -1, 8
        )
        self.path = Paths(base, raw).get("trade", 2, 8, 4)
        weight = weights(base.locator, 2, 8)
        self.code = {
            k: choices(self.values(k, weight), self.path.order, self.pointer) for k in VOTES
        }

    def values(self, tag, w):
        return vote(tag, self.old, self.odds, self.hard, self.late, w)

    def verify_fixed(self, u, v, names, stored):
        w = weights(self.base.locator, u, v)
        order = np.argsort(-self.base.p * w, axis=1, kind="stable")
        pos = order.argsort(1)
        for key in names:
            z = self.values(key, w)
            for k in range(1, 9):
                guess = np.where(pos < k, z, -np.inf).argmax(1)
                require(
                    np.array_equal(2 * guess + 1, stored[f"capacity_at_{u}_{v}_{key}_{k}"]),
                    "Wrong fixed prefix",
                )

    def get(self, first, route, batches, names):
        idx, count = sort_events(priorities(first, self.path.bids, route), batches)
        act = action(self.path.order, count, self.base.cost)
        batches.verify(act.mask)
        data = {
            k: Answer(act, self.code[k][np.arange(self.n), count]).checked(self.base.y)
            for k in names
        }
        return idx, data
