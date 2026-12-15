"""Exchange one hard capacity for a nonnegative price, preserving every arrival bound."""

from dataclasses import dataclass
from math import prod

import numpy as np

from .native import extension
from .nest_cost import Lattice, allot
from .nest_mixed import Mixed


@dataclass
class Payment:
    total: float
    bound: np.ndarray
    shown: np.ndarray
    price: float
    excess: int
    cells: int
    skipped: int


class TwoLimits:
    """The fee of a dropped capacity is subtracted from each candidate date.
    Every computed upper bound is valid, including intermediate price probes.
    """

    def __init__(self, t, w, caps, allowed, z, cells):
        self.base = Lattice(t, w, caps, allowed, z, cells=cells, drop=True)
        a = self.base.ids
        active = z[:, a].T == 0
        fees = (
            active[None, :, :] & (np.arange(4)[:, None, None] <= np.arange(3)[None, None, :])
        ) * t.cost[a, None]
        fees[~self.base.option] = 0
        self.fees = fees
        residual = np.asarray(caps, dtype=np.int64) - (z == 1) @ t.cost
        self.spare = np.minimum(residual, fees.max(axis=0).sum(axis=0))
        self.versions = []
        if not len(a):
            return
        for d in range(3):
            hard = fees.copy()
            hard[:, :, d] = 0
            b = self.spare.copy()
            b[d] = 0
            for k in range(3):
                g = int(np.gcd.reduce(hard[:, :, k].ravel(), initial=0))
                if g > 1:
                    b[k] //= g
                    hard[:, :, k] //= g
            states = prod(int(i) + 1 for i in b)
            size = (1 + len(a)) * states
            if size <= min(cells, 36000000) and states <= 1000000:
                self.versions.append((size, d, b.tolist(), hard.astype("i")))
        self.versions.sort(key=lambda j: j[:2])

    def offers(self, gain, variant, count):
        size, d, b, hard = variant
        core = self.base
        a = core.ids
        if (
            gain.shape != core.z.shape
            or np.any((core.z != 0) & (gain != 0))
            or not np.isfinite(gain).all()
            or count < 1
        ):
            raise ValueError("Check credits and iteration cap")
        v = np.zeros((4, len(a)))
        v[:3] = gain[::-1, a].cumsum(axis=0)[::-1]
        free = self.fees[:, :, d]
        cap = int(self.spare[d])
        high = 1 + np.ptp(v, axis=0).sum()
        cols = np.arange(len(a))
        price = 0.0
        left = right = None
        for _ in range(count):
            best, times, locked = extension("nest_cost").run(v - price * free, hard, core.option, b)
            value = core.base + best + price * cap
            force = np.where(core.allowed, value, -np.inf)
            force[:, a] = core.base + locked + price * cap
            when = core.start.copy()
            when[a] = times
            used = int(free[times, cols].sum())
            mask = when[None, :] <= np.arange(3)[:, None]
            excess = used - cap
            yield Payment(value, force, mask, price, excess, size, d)
            if not excess or (price == 0 and excess < 0):
                break
            intercept = v[times, cols].sum()
            if excess > 0:
                left = (float(intercept), excess, price)
            else:
                right = (float(intercept), excess, price)
            if right is None:
                price = float(high)
                continue
            if left is None:
                break
            crossing = (left[0] - right[0]) / (left[1] - right[1])
            if not left[2] + 1e-14 < crossing < right[2] - 1e-14:
                break
            price = float(crossing)


class Priced(Mixed):
    """Use the dual only when a full table exceeds the cell limit."""

    def __init__(self, *args, price_steps=12, price_rounds=2, **kwargs):
        super().__init__(*args, **kwargs)
        if price_steps < 1 or price_rounds < 1:
            raise ValueError("Check sweep caps")
        self.price_steps = price_steps
        self.price_rounds = price_rounds
        self.authorized = self.buffer = self.pass_rows = self.tighter = self.paid_probes = 0

    def push(self, allowed, z, old, upper, k, i):
        if self.close(upper):
            return
        try:
            Lattice(self.t, self.w, self.caps, allowed, z, cells=self.cells)
        except OverflowError:
            pass
        else:
            return super().push(allowed, z, old, upper, k, i)
        try:
            limit = TwoLimits(self.t, self.w, self.caps, allowed, z, self.cells)
        except OverflowError:
            return super().push(allowed, z, old, upper, k, i)
        if not limit.versions:
            return super().push(allowed, z, old, upper, k, i)
        self.authorized += 1
        ref = np.stack([m.shown for m in old])
        ceiling = np.where(allowed, upper, -np.inf)
        for _ in range(self.price_rounds):
            credit = (
                allot(self.t, self.w, z, ref) + allot(self.t, self.w, z, ref, reverse=True)
            ) * 0.5
            top = -np.inf
            plan = None
            for v in limit.versions:
                for offer in limit.offers(credit, v, self.price_steps):
                    self.buffer = max(self.buffer, offer.cells)
                    self.pass_rows += offer.cells
                    self.paid_probes += 1
                    ceiling = np.minimum(ceiling, offer.bound)
                    upper = min(upper, offer.total, float(ceiling.max(0).min()))
                    if offer.excess <= 0:
                        score = self.save(offer.shown)
                        if score > offer.total + self.margin:
                            raise ArithmeticError("Incorrect dual bound")
                        if score > top:
                            top = score
                            plan = offer.shown
                    if self.close(upper):
                        return
                cut = allowed & (ceiling > self.best + self.margin)
                if np.any(allowed != cut):
                    self.rest = max(self.rest, self.best + self.margin)
                    self.tighter += int(allowed.sum() - cut.sum())
                    if cut.any(0).all():
                        self.submit(cut, old, upper)
                    return
            if plan is None or np.array_equal(ref, plan):
                break
            ref = plan
        return super().push(allowed, z, old, upper, k, i)
