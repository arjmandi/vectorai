"""Read the same offer at admissible quotation boundaries, with or without gaps."""

from dataclasses import dataclass

import numpy as np

from .quotation_flow import Process, intervals, totals
from .quotation_order import contiguous, greedy, ordered, search, validate

BASE = ("paths", "whole", "singleton", "endpoint", "uniform")
FIELDS = (*BASE, "direct")
METHODS = (*FIELDS, "word", "lexical")
SHOW = (
    *("interval_" + x for x in METHODS),
    *("any_" + x for x in METHODS),
    "prefix",
    "density",
    "greedy",
)


@dataclass
class Market:
    inside: np.ndarray
    sets: np.ndarray

    @classmethod
    def from_field(cls, q, grid, local):
        if len(grid) != len(FIELDS) or len(local) != 2:
            raise ValueError("Check number of forecasts")
        r = len(q.sizes)
        inside = q.interpolate(grid)
        cells = intervals(r)
        # Full-grid direct responses can decrease at either end. Project just
        # their endpoint allocation onto nonnegative masses for the set version.
        fixed = inside[-1]
        left = np.diff(np.r_[0, fixed[0]])
        right = -np.diff(np.r_[fixed[:, -1], 0])
        score = (left + right).clip(min=0.0)
        direct = totals(score * (fixed[0, -1] / score.sum() if score.sum() > 0 else 0))
        values = [Process.from_grid(field).capture(q.share) for field in grid[: len(BASE)]]
        for j, y in enumerate(values):
            if not np.allclose(y[cells], inside[j], atol=2.0e-6, rtol=1.0e-6):
                raise ArithmeticError("Path interpretation changed an interval")
        sets = np.stack([*values, direct, *local])
        if not np.isfinite(sets).all() or np.any(sets < -1.0e-8) or np.any(sets[:, 0] != 0):
            raise ArithmeticError("Invalid subset credits")
        return cls(np.concatenate((inside, sets[len(FIELDS) :, cells])), sets)

    def serve(self, sizes, limits):
        windows, v = contiguous(sizes, limits, self.inside)
        family = search(sizes, limits, self.sets)
        r = len(sizes)
        density = self.sets[0, 1 << np.arange(r)] / sizes
        orders = np.stack(
            [np.arange(r), np.argsort(-density, kind="stable"), greedy(sizes, self.sets[0])]
        )
        extra = ordered(sizes, limits, orders)
        plan = np.concatenate((windows, family.masks, extra))
        validate(sizes, limits, plan)
        comparable = [i for i, k in enumerate(METHODS) if k != "direct"]
        if np.any(v[comparable] > family.value[comparable] + 1e-5):
            raise ArithmeticError("A subset optimization missed a feasible trajectory")
        if np.any(self.sets[0, extra].sum(1) > family.value[0] + 1.0e-8):
            raise ArithmeticError("Greedy exceeded exact solution")
        return plan, v, family.value
