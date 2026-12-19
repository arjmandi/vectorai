"""Reuse the search for runner-up views when testing every arrival date."""

from operator import index

import numpy as np

from .nest_floor import envelope
from .nest_sheet import Joint, Layer, charge, restrictions


class ReservePlan(Joint):
    """Continue from already paid independent upper bounds and feasible baselines."""

    def __init__(self, *args, reserve=257, relative=0.04, **kwargs):
        super().__init__(*args, **kwargs)
        self.count = index(reserve)
        if self.count < 0 or not self.probe or not 0 <= relative <= 1:
            raise ValueError("Check reserve search")
        self.relative = relative
        self.fees = []
        self.prices = None
        self.visits = self.pruned = self.truncated = self.saved = self.projected = 0

    def relax(self, k, z, cut):
        a = super().relax(k, z, cut)
        if self.prices is not None:
            a = np.minimum(a, self.prices[k])
        return a

    def calculate(self, k, z):
        short = self.t.shorten(z)
        v = short.board
        if v is None:
            value = float(self.t.fractions(short.low) @ self.w)
            return Layer(z.copy(), z == 1, value, value)
        factor = self.t.gradient(short.low + v.full, self.w) * v.mass
        b = int(self.caps[k]) - short.spent
        fit = v.optimize(
            factor, b, nodes=self.inner, steps=self.steps, tol=self.tol, per_topic=True, screens=1
        )
        plan = short.expand(fit.mask)
        base = float(self.t.fractions(short.low) @ self.w)
        value = float(self.t.value(plan, self.w))
        if abs(value - base - fit.value) > 1.0e-9 * max(self.w.sum(), 1.0):
            raise ArithmeticError("Incorrect score after contraction")
        self.paths += fit.paths
        self.nodes += fit.nodes
        self.projected += 1
        self.saved += short.spent * fit.paths
        return Layer(z.copy(), plan, value, max(value, base + fit.upper))

    def resume(self, independent, upper, *feasible):
        """upper[k] must be valid for every display at cap k in the same model."""
        if self.started:
            raise RuntimeError("Already started")
        self.started = True
        raw = np.ones((self.m + 1, self.n), bool)
        allowed, locks = restrictions(raw, self.t.cost, self.caps)
        masks = np.asarray(independent)
        s = np.asarray(upper, dtype=float)
        if (
            masks.shape != (self.m, self.n)
            or masks.dtype != bool
            or s.shape != (self.m,)
            or not np.isfinite(s).all()
            or np.any(masks @ self.t.cost > self.caps)
        ):
            raise ValueError("Check the independent views")
        values = self.t.value(masks, self.w)
        if (values > s + self.margin).any():
            raise ValueError("Inconsistent bounds")
        single = [
            Layer(z.copy(), masks[k].copy(), float(values[k]), max(float(s[k]), float(values[k])))
            for k, z in enumerate(locks)
        ]
        self.top = charge(single)
        self.uncoupled = float(values.sum())
        self.independent = masks.copy()
        for plan in feasible:
            self.save(np.asarray(plan))
        if self.top + self.margin < self.best:
            raise ValueError("Impossible upper bound")
        if not (masks[:-1] & ~masks[1:]).any():
            self.save(masks)
        if self.top <= self.best + self.m * self.tol:
            self.rest = self.top
            return self.snapshot()
        self.maximum, _ = self.t.linear(np.eye(self.t.d), self.caps)
        self.paths += self.t.d
        self.prices = np.zeros((self.m, 2, self.n))
        gap = self.top - self.best
        for k, r in enumerate(single):
            if self.count:
                x = envelope(
                    self.t,
                    self.w,
                    self.caps[k],
                    r.lock,
                    r.upper - gap,
                    steps=self.count,
                    peak=self.maximum[:, k],
                    ceil=r.upper,
                    relative=self.relative,
                    revise=True,
                )
                self.prices[k] = x.forced
                self.visits += x.visits
                self.paths += x.paths
                self.pruned += x.prunes
                self.truncated += x.capped
                self.fees.append((x.visits, x.paths, x.capped))
                j = np.argmax(x.scores)
                if x.scores[j] > r.value:
                    r.value, r.shown = float(x.scores[j]), x.plans[j].copy()
                r.upper = min(r.upper, max(r.value, x.upper))
            else:
                self.prices[k] = super().relax(k, r.lock, r.upper)
            r.forced = self.prices[k]
        self.submit(allowed, single, charge(single))
        return self.snapshot()
