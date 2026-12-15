"""Vary numerical precision only when an affordable purchase could change."""

from dataclasses import dataclass

import numpy as np

from .harmonic import Prices
from .harmonic_bound import Limited
from .native import extension


@dataclass(frozen=True)
class Decision:
    paid: np.ndarray
    first: np.ndarray
    level: np.ndarray
    examined: np.ndarray
    rounds: np.ndarray
    exact: np.ndarray
    calls: int


class Adaptive:
    def __init__(
        self, width, a, b, start=5, *, middle=0, mode="rank", levels=1024, k=10, pad=2e-12
    ):
        if type(middle) is not int or (middle and middle <= start):
            raise ValueError("Check second stage")
        cuts = (start, middle) if middle else (start,)
        self.routines = [
            Limited(width, a, b, n, k, mode=mode, levels=levels, pad=pad) for n in cuts
        ]
        self.exact = Prices(width, a, b, k=k)
        self.width = width

    def buy(self, p, fee, cap, *, block=50, power=0.5):
        prices = np.asarray(fee)
        budgets = np.asarray(cap)
        x = np.asarray(p, dtype=float)
        if x.ndim != 2:
            raise ValueError("Expected probability matrix")
        n, m = len(x), self.width
        if (
            prices.shape != (n, m)
            or prices.dtype.kind not in "iu"
            or not n
            or type(block) is not int
            or not 1 <= block <= 4096
            or prices.min() < 1
            or int(prices.max()) * block * m > 2**60
            or budgets.dtype.kind not in "iu"
            or budgets.shape != ((n + block - 1) // block,)
            or budgets.min() < 0
            or int(budgets.max()) >= 2**62
            or power not in (0.0, 0.5, 1.0, 1.5)
        ):
            raise ValueError("Check prices, block length, powers and budgets")
        check = extension("harmonic_check").decisions
        scale = prices**power
        val, lower, upper = self.routines[0].box(x)
        val /= scale
        lower /= scale
        upper /= scale
        paid = np.zeros_like(prices, dtype=bool)
        active = np.ones(len(budgets), dtype=bool)
        done = np.zeros(n, dtype=bool)
        rounds = np.zeros(len(active), dtype=int)
        level = np.zeros(n, dtype=int)
        nodes = np.full(n, self.routines[0].base.count, dtype=np.int32)
        start = np.arange(0, n, block)
        calls = 0
        while True:
            rounds += active
            paid, disputed = check(val, lower, upper, prices, budgets, block, paid, active)
            calls += 1
            if calls == 1:
                initial = paid.copy()
            if not np.any(disputed):
                break
            if np.any(disputed & done):
                raise ArithmeticError("Requested further precision after an exact call")
            active = np.logical_or.reduceat(disputed, start)
            level[disputed] += 1
            for i in np.unique(level[disputed]):
                which = disputed & (level == i)
                if i == len(self.routines):
                    new = np.maximum(0.0, self.exact(x[which])) / scale[which]
                    if np.any(new < lower[which] - 2e-13) or np.any(new > upper[which] + 2e-13):
                        raise ArithmeticError("Exact price outside conditional interval")
                    val[which] = lower[which] = upper[which] = new
                    nodes[which] += self.exact.count
                    done[which] = True
                else:
                    step = self.routines[i]
                    mid, lo, hi = step.box(x[which])
                    lo = np.maximum(lower[which], lo / scale[which])
                    hi = np.minimum(upper[which], hi / scale[which])
                    if np.any(lo > hi):
                        raise ArithmeticError("Inconsistent successive price intervals")
                    nodes[which] += step.base.count
                    lower[which], upper[which] = lo, hi
                    val[which] = np.clip(mid / scale[which], lo, hi)
        if np.any(np.add.reduceat((paid * prices).sum(1), start) > budgets):
            raise ArithmeticError("Exceeded queue allowance")
        return Decision(paid, initial, level, nodes, rounds, done, calls)
