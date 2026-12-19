"""Fixed-batch input allowances with optional, fully paid replacement prompts."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Allocation:
    index: np.ndarray
    paid: int
    utility: float
    cap: int
    floor: int


def allocate(cost, estimate, cap, allow=None, minimum=None):
    """Multiple-choice knapsack, one admissible option per item.

    Costs are integers. Comparisons of estimated gains use float64. If a
    minimum utility is supplied, choose the first budget able to attain it,
    or fail. At a fixed cap prefer the cheaper of two equal-value choices.
    """
    fees = np.asarray(cost)
    score = np.asarray(estimate, dtype=float)
    legal = np.ones_like(fees, bool) if allow is None else np.asarray(allow)
    if (
        fees.ndim != 2
        or not fees.size
        or fees.dtype.kind not in "iu"
        or fees.max() > 1000000
        or fees.min() < 0
        or score.shape != fees.shape
        or not np.isfinite(score).all()
        or legal.shape != fees.shape
        or legal.dtype.kind != "b"
        or not legal.any(axis=1).all()
        or not isinstance(cap, (int, np.integer))
        or cap < 0
        or (minimum is not None and not np.isfinite(minimum))
    ):
        raise ValueError("Check feasible choices, prices, target and estimates")
    n, m = fees.shape
    fees = fees.astype(np.int64)
    rows = np.arange(n)
    base = np.where(legal, fees, fees.max() + 1).min(axis=1)
    floor = int(base.sum())
    limit = min(int(np.where(legal, fees, 0).max(axis=1).sum()), max(int(cap), floor))
    r = limit - floor
    if n * (r + 1) > 40000000 or m > np.iinfo(np.int16).max:
        raise ValueError("Batch outside declared workspace limit")
    back = np.full((n, r + 1), -1, np.int16)
    z = np.full(r + 1, -np.inf)
    z[0] = 0.0
    reach = 0
    for i in range(n):
        tmp = np.full_like(z, -np.inf)
        upper = 0
        for j in np.flatnonzero(legal[i]):
            c = int(fees[i, j] - base[i])
            if c > r:
                continue
            stop = min(c + reach, r) + 1
            span = slice(c, stop)
            values = z[: stop - c] + score[i, j]
            better = values > tmp[span]
            np.copyto(tmp[span], values, where=better)
            back[i, span][better] = j
            upper = max(stop - 1, upper)
        reach = upper
        z = tmp
    if minimum is None:
        end = int(np.argmax(z))
    else:
        accept = np.flatnonzero(z >= minimum)
        if not len(accept):
            raise ValueError("Cannot reach required score")
        end = int(accept[0])
    out = np.empty(n, int)
    j = end
    for i in reversed(range(n)):
        a = int(back[i, j])
        if a < 0:
            raise ArithmeticError("Unattainable selected choice")
        out[i] = a
        j -= int(fees[i, a] - base[i])
    if (
        j
        or not legal[rows, out].all()
        or fees[rows, out].sum() != end + floor
        or abs(score[rows, out].sum() - z[end]) > 1e-8
    ):
        raise ArithmeticError("Inconsistent bill or gain")
    return Allocation(out, end + floor, float(z[end]), max(int(cap), floor), floor)


def first(bill, score, pct, minimum=None):
    if bill.ndim != 2 or bill.shape[1] != 16 or not 1 <= pct <= 100:
        raise ValueError("Check number of masks and reading share")
    allow = np.ones_like(bill, bool)
    allow[:, 0] = False
    return allocate(bill, score, int(bill[:, 15].sum()) * pct // 100, allow, minimum)


def upgrades(bill, plan, estimate, pct, unknown=None):
    """The diagonal means retain the first answer. No extra purchase there."""
    if (
        bill.ndim != 2
        or bill.shape[1] != 16
        or plan.index.shape != (len(bill),)
        or not np.all((plan.index > 0) & (plan.index < 16))
        or not 1 <= pct <= 100
    ):
        raise ValueError("Check requests, initial choices and budget")
    rows = np.arange(len(bill))
    keep = plan.index
    if int(bill[rows, keep].sum()) != plan.paid:
        raise ValueError("Incorrect initial payment")
    allowed = (np.arange(16)[None, :] & keep[:, None]) == keep[:, None]
    v = np.array(estimate, dtype=float, copy=True)
    if unknown is not None:
        denied = np.asarray(unknown)
        if denied.shape != keep.shape or denied.dtype.kind != "b":
            raise ValueError("Expected initial abstention flags")
        allowed.fill(False)
        allowed[:, 15] = denied
        v.fill(1.0)
    cost = bill.copy()
    cost[rows, keep] = 0
    v[rows, keep] = 0.0
    allowed[rows, keep] = True
    target = int(bill[:, 15].sum()) * pct // 100
    return allocate(cost, v, max(0, target - plan.paid), allowed)
