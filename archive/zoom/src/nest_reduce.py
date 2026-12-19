"""Eliminate mandatory and forbidden coordinates exactly before hard-cost evaluation."""

from dataclasses import dataclass

import numpy as np

from .claim_sheet import Topics, limits
from .native import extension


@dataclass
class Restriction:
    board: Topics | None
    ids: np.ndarray
    lock: np.ndarray
    low: np.ndarray
    spent: int

    def expand(self, masks):
        out = np.broadcast_to(self.lock == 1, (*masks.shape[:-1], len(self.lock))).copy()
        out[..., self.ids] = masks
        return out

    def lift(self, raw, add):
        value = raw.max() + add
        out = np.full((2, len(self.lock)), -np.inf)
        out[0, self.lock == -1] = value
        out[1, self.lock == 1] = value
        out[:, self.ids] = raw + add
        return out


class Reduced(Topics):
    def __init__(self, p, q, cost):
        super().__init__(p, q, cost)
        self.p = np.ascontiguousarray(p, dtype=float)
        self.q = np.ascontiguousarray(q, dtype=float)
        self.short = None
        self.builds = self.skipped = self.saved = 0

    def shorten(self, lock):
        z = self.lock(lock)
        if self.short is not None and np.array_equal(self.short.lock, z):
            return self.short
        low = self.gains(z == 1)
        ids = np.flatnonzero(z == 0)
        fee = int(self.cost[z == 1].sum())
        if len(ids):
            p, q, mass = extension("claim_restrict").apply(self.p, self.q, z)
            small = Topics(p, q, self.cost[ids])
            # Both checks cover every endpoint of this conditional recoding.
            goal = self.gains(z != -1)
            err = max(abs(mass + self.full - goal).max(), abs(low + small.full - goal).max())
            if err > 1.0e-10 * max(1.0, self.full.max()):
                raise ArithmeticError("Incorrect conditional chain")
        else:
            small = None
        self.builds += 1
        self.short = Restriction(small, ids, z.copy(), low, fee)
        return self.short

    def smaller(self, z, cap):
        if z is None:
            return False
        active = np.count_nonzero(z == 0)
        if (
            active < 2
            or active < self.n * 0.45
            or (active <= self.n * 0.82 and (self.cost[z == 1].sum() >= cap * 0.4 or active < 42))
        ):
            return True
        self.skipped += 1
        return False

    def linear(self, weight, caps, lock=None, price=0.0):
        w = np.asarray(weight, dtype=float)
        b = limits(caps)
        z = self.lock(lock)
        if (
            not self.smaller(z, b.max())
            or not np.isfinite(price)
            or price < 0
            or (w < 0).any()
            or not np.isfinite(w).all()
        ):
            return super().linear(w, b, z, price)
        v = self.shorten(z)
        if (b < v.spent).any():
            raise ValueError("Check mandatory cost")
        extra = (w @ v.low)[..., None] - price * v.spent
        self.saved += v.spent
        if v.board is None:
            shape = (*w.shape[:-1], len(b))
            return np.broadcast_to(extra, shape).copy(), np.broadcast_to(
                z == 1, (*shape, self.n)
            ).copy()
        top, masks = v.board.linear(w, b - v.spent, price=price)
        return top + extra, v.expand(masks)

    def sensitivity(self, weights, cap, lock=None):
        w = np.asarray(weights, dtype=float)
        z = self.lock(lock)
        if not self.smaller(z, cap) or (w < 0).any() or not np.isfinite(w).all():
            return super().sensitivity(w, cap, z)
        v = self.shorten(z)
        if cap < v.spent:
            raise ValueError("Check mandatory cost")
        extra = float(w @ v.low)
        self.saved += v.spent
        if v.board is None:
            return np.where(np.asarray([z == -1, z == 1]), extra, -np.inf), z == 1
        scores, mask = v.board.sensitivity(w, cap - v.spent)
        return v.lift(scores, extra), v.expand(mask)
