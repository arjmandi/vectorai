"""Allocate exact reads to uncertain changes. No reference scores or human judgments."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Choice:
    value: float
    cut: float
    reads: np.ndarray
    changed: np.ndarray
    priority: np.ndarray
    steps: int
    residual: float


def quota(eligible, share):
    if not 0 <= share <= 1 or eligible.dtype != bool:
        raise ValueError("Check exact-read allowance")
    return int(np.floor(share * int(eligible.sum())))


def top(priority, eligible, n):
    if (
        priority.shape != eligible.shape
        or eligible.dtype != bool
        or priority.ndim != 1
        or not 0 <= n <= int(eligible.sum())
        or not np.isfinite(priority).all()
    ):
        raise ValueError("Invalid priorities")
    indices = np.flatnonzero(eligible)
    order = np.argsort(-priority[indices], kind="stable")
    choose = np.zeros(len(priority), bool)
    choose[indices[order[:n]]] = True
    return choose


def projected_score(p, choices, bought):
    """Ratio of conditional expected counts on the proposed claims."""
    truth = p.sum()
    correct = p[choices | bought].sum()
    called = p[bought].sum() + (choices & ~bought).sum()
    return float(2 * correct / (truth + called)) if truth + called else 0.0


def optimize(p, ptr, eligible, share, mode="ratio", max_steps=64):
    """Dinkelbach steps for the ratio of expectations. Each step is separable plus a top-k."""
    p = np.asarray(p, dtype="d")
    if (
        p.ndim != 1
        or np.any((p < 0) | (p > 1))
        or not np.isfinite(p).all()
        or ptr.ndim != 1
        or len(ptr) != len(eligible) + 1
        or ptr[0] != 0
        or ptr[-1] != len(p)
        or np.any(np.diff(ptr) < 0)
        or np.any(np.diff(ptr)[~eligible] > 0)
    ):
        raise ValueError("Each proposal needs a probability and an eligible owner")
    n = quota(eligible, share)
    group = np.repeat(np.arange(len(eligible)), np.diff(ptr))
    v = 1.0
    for step in range(1, max_steps + 1):
        chosen = p > v / 2
        if mode == "copy":
            chosen[:] = False
            risk = (2 - v) * p
        elif mode in ("ratio", "count", "error"):
            risk = p if mode == "count" else np.minimum((2 - v) * p, v * (1 - p))
        else:
            raise ValueError("Unknown decision loss")
        price = np.bincount(group, weights=risk, minlength=len(eligible))
        reads = top(price, eligible, n)
        val = projected_score(p, chosen, reads[group])
        residual = abs(val - v)
        if mode != "ratio" or residual <= 5e-14:
            return Choice(val, v / 2, reads, chosen, price, step, residual)
        v = val
    raise ArithmeticError("Could not solve the projected ratio")


def cost_model(remain, pairs, depth=12):
    """Approximate multiply-accumulates. Include all directed relations when re-reading."""
    t = np.asarray(remain, "d")
    n = np.asarray(pairs, "d")
    if (t < 2).any() or (n < 0).any() or not 0 <= depth <= 12:
        raise ValueError("Invalid work estimates")
    width = 768
    layers = depth * (12 * t * width**2 + 2 * t**2 * width)
    head = n * (12 * t + t * width + 4 * width**2 + width * 64 * 97)
    return layers + head


@dataclass
class BudgetChoice:
    value: float
    upper: float
    cut: float
    reads: np.ndarray
    changed: np.ndarray
    priority: np.ndarray
    steps: int
    residual: float
    capacity: float
    spent: float
    split: int


def weighted(p, ptr, eligible, share, costs, max_steps=64):
    """Fractional upper envelope with one split. Return a feasible filled 0/1 selection."""
    p = np.asarray(p, dtype="d")
    costs = np.asarray(costs, dtype="d")
    if (
        p.ndim != 1
        or np.any((p < 0) | (p > 1))
        or not np.isfinite(p).all()
        or ptr.ndim != 1
        or eligible.dtype != bool
        or len(ptr) != len(eligible) + 1
        or ptr[0] != 0
        or ptr[-1] != len(p)
        or np.any(np.diff(ptr) < 0)
        or np.any(np.diff(ptr)[~eligible] > 0)
        or costs.shape != eligible.shape
        or not np.isfinite(costs).all()
        or np.any(costs[eligible] <= 0)
        or not 0 <= share <= 1
    ):
        raise ValueError("Check probabilities, recipients and costs")
    allowed = np.flatnonzero(eligible)
    capacity = float(share * costs[allowed].sum())
    group = np.repeat(np.arange(len(eligible)), np.diff(ptr))
    v = 1.0
    mass = p.sum()
    for step in range(1, max_steps + 1):
        chosen = p > v / 2
        risk = np.minimum((2 - v) * p, v * (1 - p))
        price = np.bincount(group, weights=risk, minlength=len(eligible))
        order = allowed[np.argsort(-price[allowed] / costs[allowed], kind="stable")]
        lengths = costs[order].cumsum()
        count = np.searchsorted(lengths, capacity, side="right")
        reads = np.zeros(len(eligible), bool)
        reads[order[:count]] = True
        spent = float(costs[reads].sum())
        split = -1
        weights = reads.astype("d")
        if count < len(allowed) and capacity > spent:
            split = int(order[count])
            weights[split] = min((capacity - spent) / costs[split], 1)
        w = weights[group]
        correct = float(p[chosen].sum() + (p[~chosen] * w[~chosen]).sum())
        given = float((p * w).sum() + (1 - w[chosen]).sum())
        value = 2 * correct / (given + mass) if given + mass else 0.0
        residual = abs(value - v)
        if residual <= 5e-14:
            for j in order[count:]:
                if spent + costs[j] <= capacity:
                    reads[j] = True
                    spent += float(costs[j])
            lo = projected_score(p, chosen, reads[group])
            if lo > value + 1e-10 or spent > capacity + 1e-10 * max(spent, 1):
                raise ArithmeticError("Fractional relaxation violated")
            return BudgetChoice(
                lo, value, v / 2, reads, chosen, price, step, residual, capacity, spent, split
            )
        v = value
    raise ArithmeticError("Could not solve the fractional ratio")
