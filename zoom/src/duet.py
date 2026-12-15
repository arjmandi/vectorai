"""Independent bounded evidence from two readers. Exact decision and offline proof price."""

from dataclasses import dataclass

import numpy as np

from .inspection_pairs import validate


@dataclass(frozen=True)
class Rule:
    small_cap: float
    small_target: float
    small_slope: float
    big_cap: float
    big_target: float
    big_slope: float
    outside: float
    directions: int = 1
    base: str = "beam1"

    def __post_init__(self):
        if self.base not in {"beam1", "beam2"} or self.directions not in [1, 2]:
            raise ValueError("Invalid fallback or pair direction")
        vals = np.asarray(
            [
                self.small_cap,
                self.small_target,
                self.small_slope,
                self.big_cap,
                self.big_target,
                self.big_slope,
                self.outside,
            ],
            float,
        )
        if not np.isfinite(vals).all() or min(vals[[0, 2, 3, 5]]) < 0.0:
            raise ValueError("Invalid correction")
        if (self.small_cap > 0 and self.small_slope <= 0) or (
            self.big_cap > 0 and self.big_slope <= 0
        ):
            raise ValueError("Each active reader must have a positive slope")

    def little(self, x):
        return np.clip(
            (np.asarray(x, float) - self.small_target) * self.small_slope, -self.small_cap, 0.0
        )

    def big(self, x):
        return np.clip(
            (np.asarray(x, float) - self.big_target) * self.big_slope, -self.big_cap, 0.0
        )


@dataclass
class Verdict:
    selected: np.ndarray
    small: np.ndarray
    big: np.ndarray
    rounds: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


def complete(prior, width, small, big, rule):
    base = validate(prior, width)
    tiny = rule.little(small)
    head = rule.big(np.asarray(big)[:, :, : rule.directions].max(2))
    if tiny.shape != base.shape or head.shape != base.shape or not np.isfinite(tiny + head).all():
        raise ValueError("Invalid observations")
    return np.column_stack([base + tiny + head, np.full(len(base), rule.outside)]).argmax(1)


def resolve(prior, width, read_small, read_big, rule, expensive_first=False):
    """Reveal only unresolved components. Callbacks take vectorized row and item indices."""
    base = validate(prior, width)
    n, k = base.shape
    # In a maximum of orientations, a partial measurement always supplies a lower bound.
    slo = np.full_like(base, -rule.small_cap)
    shi = np.zeros_like(base)
    blo = np.full_like(base, -rule.big_cap)
    bhi = np.zeros_like(base)
    small = np.zeros_like(base, bool)
    big = np.zeros((n, k, 2), bool)
    rounds = np.zeros(n, int)
    outside = np.full(n, rule.outside)
    lo = np.column_stack([base + slo + blo, outside])
    hi = np.column_stack([base, outside])
    rows = np.arange(n)
    for _ in range(k * (1 + rule.directions) + 1):
        leader = lo[rows].argmax(1)
        rival = hi[rows].copy()
        rival[np.arange(len(rows)), leader] = -np.inf
        challenger = rival.argmax(1)
        gap = lo[rows, leader] - hi[rows, challenger]
        use = (gap < 0) | ((gap == 0) & (leader > challenger))
        rows = rows[use]
        if not len(rows):
            return Verdict(lo.argmax(1), small, big, rounds, lo, hi)
        rounds[rows] += 1
        pending = lo[rows, :k] < hi[rows, :k]
        top = np.where(pending, hi[rows, :k], -np.inf)
        chosen = top.argmax(1)
        if not pending[np.arange(len(rows)), chosen].all():
            raise ArithmeticError("Inconsistent envelope")
        take = shi[rows, chosen] > slo[rows, chosen]
        if expensive_first:
            take &= blo[rows, chosen] == bhi[rows, chosen]
        if take.any():
            i, j = rows[take], chosen[take]
            if small[i, j].any():
                raise ArithmeticError("Duplicated small probe")
            value = np.asarray(read_small(i.copy(), j.copy()), float)
            if value.shape != i.shape or not np.isfinite(value).all():
                raise ValueError("Missing small evidence")
            slo[i, j] = shi[i, j] = rule.little(value)
            small[i, j] = True
        if not take.all():
            i, j = rows[~take], chosen[~take]
            d = big[i, j, 0].astype(int)
            if (d >= rule.directions).any() or big[i, j, d].any():
                raise ArithmeticError("Duplicated large probe")
            value = np.asarray(read_big(i.copy(), j.copy(), d.copy()), float)
            if value.shape != i.shape or not np.isfinite(value).all():
                raise ValueError("Missing large evidence")
            blo[i, j] = np.maximum(blo[i, j], rule.big(value))
            done = d + 1 == rule.directions
            bhi[i[done], j[done]] = blo[i[done], j[done]]
            big[i, j, d] = True
        lo[rows, chosen] = base[rows, chosen] + slo[rows, chosen] + blo[rows, chosen]
        hi[rows, chosen] = base[rows, chosen] + shi[rows, chosen] + bhi[rows, chosen]
    raise ArithmeticError("Probe budget exhausted")


def minimum(prior, width, small, big, small_price, big_price, rule):
    """A hindsight lower bound on verification cost for this specific scoring rule.
    Independent attainable intervals for all unobserved scores. Ignore fallback cost.
    """
    base = validate(prior, width)
    n, k = base.shape
    y = complete(prior, width, small, big, rule)
    low = rule.little(small)
    high = rule.big(big)
    sc = np.asarray(small_price, float)
    bc = np.asarray(big_price, float)
    if (
        sc.shape != base.shape
        or bc.shape != (n, k, 2)
        or not np.isfinite(sc).all()
        or not np.isfinite(bc).all()
        or (sc < 0).any()
        or (bc < 0).any()
    ):
        raise ValueError("Invalid costs")
    available = []
    for mask in range(1 << (1 + rule.directions)):
        little = mask & 1
        use = np.array([bool(mask & 2), bool(mask & 4)])
        num = int(use.sum())
        val = high[:, :, use].max(2) if num else -rule.big_cap
        lb = base + (low if little else -rule.small_cap) + val
        ub = base + (low if little else 0.0) + (val if num == rule.directions else 0.0)
        cost = sc * little + bc[:, :, use].sum(2)
        available.append((lb, ub, cost))
    best = np.full(n, np.inf)
    idx = np.minimum(k - 1, y)
    me = np.arange(n)
    pos = np.arange(k)[None, :]
    for lower, _, charge in available:
        value = np.where(y == k, rule.outside, lower[me, idx])
        price = np.where(y == k, 0.0, charge[me, idx])
        neighbor = np.full((n, k), np.inf)
        for _, upper, cost in available:
            wins = (value[:, None] > upper) | ((value[:, None] == upper) & (y[:, None] < pos))
            neighbor = np.minimum(neighbor, np.where(wins, cost, np.inf))
        total = price + np.where(pos == y[:, None], 0.0, neighbor).sum(1)
        best = np.minimum(best, np.where(value >= rule.outside, total, np.inf))
    if not np.isfinite(best).all():
        raise ArithmeticError("No complete witness")
    return best
