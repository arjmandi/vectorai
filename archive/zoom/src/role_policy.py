"""Convert a per-address logit and per-question direction votes to a nested allocation."""

from dataclasses import dataclass

import numpy as np

from .native import extension
from .reading_budget import log_wait
from .role_math import mixture, weights

CAPS = {"single": (1024,), "nested": (256, 512, 1024, 1536), "rank": (8, 32)}
METHODS = ("plain", "marginal", "share", "dynamic")


def displaced(ids):
    """Fixed, question-independent rotation keyed only by address."""
    if ids.ndim != 2 or ids.dtype.kind not in "ui" or np.any((ids < 0) | (ids >= 65535)):
        raise ValueError("Check addresses")
    return ((ids.astype("u8") * 2654435761 + 7601329) >> 30 & 3).astype("i")


def loss(affinity, visible):
    a, b, _ = extension("role_policy").population(affinity, visible)
    if np.any((a <= 0) | (b <= 0) | (a > b * (1 + 1e-10))):
        raise ArithmeticError("Invalid normalizers")
    return np.maximum(0.0, np.log(b) - np.log(a))


@dataclass
class Allocation:
    order: np.ndarray
    count: np.ndarray
    spent: np.ndarray
    success: np.ndarray
    fraction: np.ndarray

    def verify(self, cost, caps):
        n, m = cost.shape
        valid = np.arange(m)[None, :] < self.count[:, [-1]]
        if (
            self.order.shape != cost.shape
            or self.count.shape != (n, len(caps))
            or self.spent.shape != self.count.shape
            or self.success.shape != self.count.shape
            or self.fraction.shape != self.count.shape
            or np.any((self.count < 0) | (self.count > m))
            or np.any(self.spent > caps)
            or np.any(self.spent < 0)
            or np.any(self.order[~valid] != -1)
            or np.any(self.order[valid] < 0)
            or np.any(self.order[valid] >= m)
        ):
            raise ValueError("Check purchases")
        for t in (self.fraction, self.success, self.count):
            if np.any(np.diff(t, axis=1) < -1e-9):
                raise ArithmeticError("Lost a previous reading")
        if (
            not np.isfinite(self.fraction).all()
            or not np.isfinite(self.success).all()
            or np.any(self.fraction > 1.0 + 1e-8)
            or np.any(self.success < 0)
            or np.any(self.success > self.fraction + 1e-8)
        ):
            raise ArithmeticError("Inconsistent probabilities")
        chosen = np.where(valid, self.order, -1)
        repeat = np.sort(chosen, axis=1)
        if np.any((np.diff(repeat, axis=1) == 0) & (repeat[:, :-1] >= 0)):
            raise ValueError("Repeated address")
        lengths = np.take_along_axis(cost, chosen, axis=1) * valid
        prefix = np.pad(np.cumsum(lengths, axis=1), ((0, 0), (1, 0)))
        if np.any(np.take_along_axis(prefix, self.count, axis=1) != self.spent):
            raise ArithmeticError("Different text budget")

    def lists(self):
        return [[row[:n] for n in sizes] for row, sizes in zip(self.order, self.count, strict=True)]


class Posterior:
    def __init__(self, raw, votes, temperature, beta, histogram, shift=None):
        if raw.ndim != 2:
            raise ValueError("Use one row per question")
        self.raw = np.ascontiguousarray(raw, dtype=float)
        self.w = np.ascontiguousarray(weights(self.raw, votes, temperature, beta, shift))
        f, c = mixture(histogram)
        self.solver = extension("role_policy")
        self.factors, self.partial, self.share, self.z = self.solver.signals(self.w, f, c)

    def allocate(self, words, mode, rule, price, check=True):
        if (
            mode not in CAPS
            or rule not in METHODS
            or not (0 <= price <= 3)
            or words.shape != self.raw.shape
            or words.dtype.kind not in "ui"
            or np.any(words < 1)
            or np.any(words > 10**7)
        ):
            raise ValueError("Invalid allocation request")
        caps = np.array(CAPS[mode], "i")
        if mode == "rank":
            cost = np.ones(words.shape, "i")
            price = 0.0
        else:
            cost = np.ascontiguousarray(words, "i")
        fee = price * log_wait(np.minimum(cost, 16384), 1024)
        scale = np.ones(cost.shape) if rule == "plain" else np.exp(-fee)
        if rule == "plain":
            ref = self.raw - fee
        elif rule == "share":
            ref = self.share + 0.5 * self.partial
        else:
            ref = self.partial
        bill = Allocation(
            *self.solver.display(
                self.w, self.factors, self.partial, ref, cost, caps, scale, rule == "dynamic"
            )
        )
        if check:
            bill.verify(cost, caps)
        return bill
