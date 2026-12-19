"""Price a decision change for each observable position under a word limit."""

from dataclasses import dataclass
from operator import index

import numpy as np

from .marker_buy import positions
from .native import extension


@dataclass
class Crossing:
    # Being included is optimal when slope*(posterior - threshold) >= 0.
    slope: np.ndarray
    threshold: np.ndarray

    def value(self, channel):
        """Expected change under the actual forecast and under perfect observation."""
        t = self.threshold
        p = channel.prior[:, None]
        if len(p) != len(t):
            raise ValueError("Check signal rows")
        # Work with joint probabilities: never divide by a rare observation's mass.
        excess = channel.true[:, :, None] - channel.mass[:, :, None] * t[:, None, :]
        on = p >= t
        reversal = np.where(on[:, None], -excess, excess)
        gain = self.slope * np.maximum(reversal, 0).sum(1)
        perfect = self.slope * np.minimum(p * (1 - t), (1 - p) * t)
        if np.any(gain > perfect + 1e-10) or (perfect < -1e-10).any():
            raise ArithmeticError("More gain than perfect information")
        return gain, np.maximum(0, perfect)


def penalties(prior, costs, caps, complete=True):
    """Minimum penalty from the other positions, excluding and including j respectively."""
    return extension("hinge").penalties(prior, positions(costs), positions(caps), complete)


def crossing(prior, costs, caps, complete=True):
    price = penalties(prior, costs, caps, complete)
    outside, inside = np.moveaxis(price, -1, 0)
    if np.any(inside < outside - 1e-10):
        raise ArithmeticError("An inclusion increased capacity")
    if complete:
        # max(exp(-inside), (1-p)*exp(-outside)).
        # Computing the threshold from the difference avoids cancellation near zero.
        slope = np.exp(-outside)
        gap = np.subtract(inside, outside, out=np.zeros_like(inside), where=np.isfinite(outside))
        step = -np.expm1(-np.maximum(gap, 0))
    else:
        # min(inside, outside+p). A threshold >=1 produces no information value.
        slope = np.ones_like(outside)
        step = np.clip(inside - outside, 0, 1)
    return Crossing(slope, step)


def single_signal(panel, price, budget):
    """One local signal at most per statement. Unused responses cannot enter its score."""
    price = np.asarray(price, float)
    work = panel.work
    cap = min(index(budget), work.n)
    if (
        cap < 0
        or price.shape != panel.claim.shape
        or not np.isfinite(price).all()
        or price.min() < 0
    ):
        raise ValueError("Invalid signal price or budget")
    count = len(panel.cost)
    cost = work.hi - work.lo
    if (cost < 1).any() or panel.claim.min() < 0 or panel.claim.max() >= count:
        raise ValueError("Invalid signal group")
    owners = np.repeat(np.arange(count), panel.cost)
    if (
        owners.shape != (work.n,)
        or not np.array_equal(owners[work.lo], panel.claim)
        or not np.array_equal(owners[work.hi - 1], panel.claim)
    ):
        raise ValueError("Signals from different statements would share paid work")
    dp = np.zeros(cap + 1)
    trace = np.full((count, cap + 1), -1, "i")
    for j in range(count):
        ix = np.flatnonzero(panel.claim == j)
        if not len(ix):
            continue
        prev = dp.copy()
        for b in np.unique(cost[ix]):
            if b > cap:
                break
            eligible = ix[cost[ix] == b]
            hit = eligible[price[eligible].argmax()]
            plus = prev[: cap + 1 - b] + price[hit]
            take = plus > dp[b:]
            dp[b:][take] = plus[take]
            trace[j, b:][take] = hit
    remaining = cap
    paid = np.zeros(work.n, bool)
    visible = np.zeros(len(price), bool)
    for j in reversed(range(count)):
        i = trace[j, remaining]
        if i >= 0:
            remaining -= cost[i]
            paid[work.lo[i] : work.hi[i]] = True
            visible[i] = True
    if (
        price[visible].sum() < dp[-1] - 1e-10
        or paid.sum() != cap - remaining
        or (visible & ~work.ready(paid)).any()
    ):
        raise ArithmeticError("Unfunded decision signal")
    return paid, visible
