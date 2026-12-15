"""A common upper bound from one affine majorant per display and the actual joint capacities."""

import math
from dataclasses import dataclass

import numpy as np

from .native import extension


@dataclass
class Limit:
    score: float
    mask: np.ndarray
    forced: np.ndarray
    zeros: int
    states: int
    touches: int


def allot(t, w, z, first, *, reverse=False):
    """Touch R at a chosen mask clipped to the current box, preserve the two endpoints."""
    weights = extension("claim_mixture").prefix
    out = np.zeros(z.shape, float)
    for k, row in enumerate(z):
        free = row == 0
        if not free.any():
            continue
        lead = np.flatnonzero(free & first[k])
        tail = np.flatnonzero(free & ~first[k])
        if reverse:
            lead, tail = lead[::-1], tail[::-1]
        a = np.flatnonzero(row > 0)
        b = np.flatnonzero(row < 0)
        order = np.concatenate([a, lead, tail, b])
        active = order[len(a) : len(order) - len(b)]
        u = weights(t.p, t.q, w, order.astype("i"))
        out[k, active] = np.maximum(np.diff(u[len(a) : len(order) - len(b) + 1]), 0.0)
    return out


class Lattice:
    """Tabulate all joint linear maxima. Exceeding memory can drop a budget for a bound."""

    def __init__(self, t, w, caps, allowed, locks, *, cells=36000000, drop=False):
        if len(caps) != 3 or cells < 1:
            raise ValueError("Check three level table")
        self.allowed = allowed
        self.ids = np.flatnonzero((locks == 0).any(0))
        self.base = float(t.value(locks > 0, w).sum())
        self.t, self.z = t, locks
        self.option = allowed[:, self.ids]
        if np.any(~self.option.any(axis=0)):
            raise ValueError("Unreachable choices")
        self.start = allowed.argmax(axis=0).astype("i")
        self.start[self.ids] = 3
        self.omitted = 0
        a = self.ids
        extra = np.asarray(caps, dtype=np.int64) - (locks == 1) @ t.cost
        if (extra < 0).any():
            raise ValueError("Overfull")
        dims = ((locks[:, a] == 0).T[None, :, :]) & (
            np.arange(4)[:, None, None] <= np.arange(3)[None, None, :]
        )
        fees = dims * t.cost[a, None]
        # Gaps from the latest allowed arrival are never charged.
        fees[~self.option] = 0
        b = np.minimum(extra, fees.max(0).sum(axis=0))
        for k in range(3):
            g = int(np.gcd.reduce(fees[:, :, k].ravel(), initial=0))
            if g > 1:
                fees[:, :, k] //= g
                b[k] //= g
        while True:
            states = math.prod(int(y) + 1 for y in b)
            if states <= 1000000 and (len(self.ids) + 1) * states <= min(cells, 36000000):
                break
            if not drop or np.max(b) == 0:
                raise OverflowError("Joint budget table too large")
            k = int(np.argmax(b))
            fees[:, :, k] = 0
            b[k] = 0
            self.omitted += 1
        self.b = b.tolist()
        self.costs = fees.astype("i")
        self.states = states
        self.work = states * len(self.ids)

    def evaluate(self, credit):
        n = self.t.n
        mask = self.start.copy()
        gain = np.asarray(credit, float)
        if (
            gain.shape != (3, n)
            or not np.isfinite(gain).all()
            or np.any((self.z != 0) & (gain != 0))
        ):
            raise ValueError("Check optional credits")
        score = self.base
        if len(self.ids):
            values = np.zeros((4, len(self.ids)))
            values[:3] = gain[::-1, self.ids].cumsum(axis=0)[::-1]
            peak, when, force = extension("nest_cost").run(values, self.costs, self.option, self.b)
            mask[self.ids] = when
            score += peak
        choices = np.where(self.allowed, score, -np.inf)
        if len(self.ids):
            choices[:, self.ids] = force + self.base
        shown = mask[None, :] <= np.arange(3)[:, None]
        return Limit(score, shown, choices, self.omitted, self.states, self.work)
