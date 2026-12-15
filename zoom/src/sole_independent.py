"""Special-case the shared solver for independent marks at each address."""

from operator import index

import numpy as np

from .claim_mask import integers
from .claim_sheet import Topics, limits
from .native import extension
from .show_evidence import add_best


class Additive(Topics):
    """Log gains add across sites. The money value of completion is still nonlinear."""

    def __init__(self, p, costs):
        x = np.asarray(p, float)
        if x.ndim != 2 or not x.size or not np.all((0 <= x) & (x < 1)):
            raise ValueError("Check mark probabilities")
        self.n, self.d = x.shape
        self.cost = integers(costs, 1, 2**31 - 1, self.n).astype(np.int64)
        self.rates = np.ascontiguousarray(-np.log1p(-x))
        self.full = self.rates.sum(0)
        self.mass = -np.expm1(-self.full)
        self.none = np.zeros(self.n, np.int32)
        for t in (self.cost, self.rates, self.full, self.mass, self.none):
            t.setflags(write=False)

    def gains(self, shown):
        a = np.asarray(shown)
        if a.ndim < 1 or a.shape[-1] != self.n or a.dtype != bool:
            raise ValueError("Boolean display required")
        return a @ self.rates

    def linear(self, weight, caps, lock=None, price=0.0):
        w = np.asarray(weight, float)
        q = float(price)
        if (
            w.ndim not in (1, 2)
            or not w.size
            or w.shape[-1] != self.d
            or not np.all((0 <= w) & (w <= 1e100))
            or not 0 <= q <= 1e100
        ):
            raise ValueError("Check the prices")
        z = self.lock(lock)
        b = limits(caps)
        if w.ndim == 1:
            return add_best(self.rates @ w - q * self.cost, self.cost, b, z)
        values = w @ self.rates.T - q * self.cost
        results = [add_best(v, self.cost, b, z) for v in values]
        return tuple(map(np.stack, zip(*results, strict=True)))

    def sensitivity(self, weights, cap, lock=None):
        if isinstance(cap, (bool, np.bool_)):
            raise ValueError("Check capacity")
        return extension("sole_limits").both(
            self.rates @ self.weight(weights), self.cost, self.lock(lock), index(cap)
        )
