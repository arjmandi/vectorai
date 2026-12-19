"""Allocate known verifier token amounts to queries with a hard shared budget."""

from dataclasses import dataclass

import numpy as np

from .action_cost import BASE
from .native import extension

SCALE = 2**20
OPTIONS = np.array(
    [
        i
        for i, (w, a) in enumerate(BASE)
        if i == 0 or (w in ("w64", "w96", "w128", "full") and a.startswith("fixed"))
    ]
)
MODES = {"round": 0, "core": 1, "full": 2}


@dataclass
class Allocation:
    actions: np.ndarray
    gain: int
    spent: int
    upper: int
    den: int
    num: int
    rounded: int
    active: int
    candidates: int
    residual: int
    transitions: int


def choose(value, cost, cap, mode="core"):
    v, c = np.asarray(value), np.asarray(cost)
    if (
        c.ndim != 2
        or c.shape != v.shape
        or not len(c)
        or not c.shape[1]
        or not all(np.issubdtype(z.dtype, np.integer) for z in (c, v))
        or c.min() < 0
        or c.max() > 8192
        or v.min() < -(2**25)
        or v.max() > 2**25
        or not isinstance(cap, (int, np.integer))
        or not 0 <= cap <= 10**8
        or mode not in MODES
    ):
        raise ValueError("Check integral utilities, costs, budget and mode")
    raw = extension("allowance").allocate(v.astype("i"), c.astype("i"), int(cap), MODES[mode])
    return Allocation(np.asarray(raw[0], int), *raw[1:])


def units(fees):
    """Remove per-invocation fees and keep only actions with known token counts."""
    if fees.ndim != 2 or fees.shape[1] != len(BASE) or not np.isfinite(fees).all():
        raise ValueError("Invalid request costs")
    widths = np.array([0] + [int(BASE[k][1][-1]) for k in OPTIONS[1:]])
    token = fees[:, OPTIONS] - (20 * widths + 16 * (widths > 0))
    if (token[:, 0] != 0).any() or (token[:, 1:] <= 0).any() or np.any(token != token.astype(int)):
        raise ValueError("Invalid token counts")
    return token.astype(int)


def gains(est, weight):
    if (
        est.ndim != 3
        or est.shape[1:] != (len(BASE), 3)
        or not np.isfinite(est).all()
        or not 0 <= weight <= 1
    ):
        raise ValueError("Invalid gains")
    value = est[:, OPTIONS, 0] + weight * est[:, OPTIONS, 1]
    return np.rint(SCALE * value).astype(int)
