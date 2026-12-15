"""Control speculative parallel reveals while returning exact scores for all prices."""

from dataclasses import dataclass
from operator import index

import numpy as np

from .price_path import Inspector, Path, vector, winners


def floor_at_k(v, k):
    cut = len(v) - k
    return np.partition(v, cut)[cut]


def preference(upper, forecast, c, k):
    """Prioritize expected optimistic challengers at five prices. No reader calls."""
    bound = np.full(len(c), np.iinfo("i8").min, "i8")
    for p in (0, 1, 2, 3, 4):
        penalty = c * p
        threshold = floor_at_k(4 * forecast - penalty, k)
        bound = np.maximum(bound, 4 * upper - penalty - threshold)
    return np.argsort(-bound, kind="stable")


def compulsory(upper, optimistic, c, k):
    """All endpoint witness payments. A subset of the full continuum lower bound."""
    n = len(c)
    order = np.arange(n, dtype="i8")
    first = optimistic * n - order
    last = first - n * c
    high = upper * n - order
    return (high >= floor_at_k(first, k)) | ((high - n * c) >= floor_at_k(last, k))


@dataclass(frozen=True)
class Schedule:
    plan: Path
    paid: np.ndarray
    necessary: np.ndarray
    batches: tuple

    def charge(self, fee):
        return int(np.sum(fee[self.paid]))


def execute(low, high, c, k, prepaid, prices, forecast, reveal, mode="refund", extra=25):
    """extra is a percentage of necessary cost, or an absolute count for the fixed batch."""
    if mode not in ("refund", "once", "fixed", "geometric", "all", "none"):
        raise ValueError("Invalid policy")
    extra = index(extra)
    inspector = Inspector(low, high, c, k)
    k = inspector.k
    c = inspector.cost
    low, remaining = inspector.low, inspector.high
    n = len(c)
    high = remaining.copy()
    prices = vector(prices, n, True)
    forecast = vector(forecast, n)
    prepaid = np.array(prepaid, copy=True)
    if (
        extra < 0
        or min(prices.min(), n) < 1
        or prepaid.shape != (n,)
        or prepaid.dtype.kind != "b"
        or np.any(prepaid & inspector.unknown)
    ):
        raise ValueError("Bad fees, visibility or budget")
    paid = prepaid.copy()
    proven = prepaid.copy()
    unknown = inspector.unknown.copy()
    forced = inspector.unknown
    batches = [int(paid.sum())] if paid.any() else []
    fee = int(prices[paid].sum())
    if mode == "none" or (mode in ("once", "refund") and extra == 0):
        priority = None
    else:
        priority = preference(high, forecast, c, k)
    while True:
        keep = winners(remaining, c, k)
        exposed = keep[unknown[keep]]
        if not len(exposed) and (mode != "all" or not unknown.any()):
            path = Path(keep, remaining[keep], c[keep], k, 0)
            return Schedule(path, paid, proven, tuple(batches))
        proven[exposed] = True
        unknown[exposed] = False
        if priority is not None:
            priority = priority[unknown[priority]]
            if mode in ("refund", "once"):
                if mode == "refund" and np.any(paid & ~proven):
                    witness = compulsory(high, remaining, c, k)
                    proven |= witness & paid & forced
                credit = (100 + extra) * int(prices[proven].sum()) // 100
                spend = credit - fee - int(prices[exposed].sum())
                if spend < 0:
                    raise RuntimeError("Insufficient earned budget")
                count = int(np.searchsorted(np.cumsum(prices[priority]), spend, side="right"))
            elif mode == "fixed":
                count = max(0, extra - len(exposed))
            elif mode == "geometric":
                count = max(0, int(np.sum(paid)) - len(exposed))
            else:
                count = len(priority)
            if count:
                extra_rows = priority[:count]
                unknown[extra_rows] = False
                exposed = np.concatenate([exposed, extra_rows])
        if paid[exposed].any():
            raise RuntimeError("Repeated read")
        values = vector(reveal(exposed.copy()), len(exposed))
        if np.any(values < low[exposed]) or np.any(values > high[exposed]):
            raise ValueError("Response outside the promised interval")
        fee += int(prices[exposed].sum())
        paid[exposed] = True
        remaining[exposed] = values
        batches.append(len(exposed))
