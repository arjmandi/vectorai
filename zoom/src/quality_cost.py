"""Optimistic work floors with a matching feasible upper bound on a finite sample."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass
class Frontier:
    lower: float
    upper: float
    price: np.ndarray
    achieved: np.ndarray
    support: np.ndarray
    probability: np.ndarray
    iterations: int


def prices(x, cost, target, multiplier):
    """Lower bound for all request-conditioned actions, even those with hindsight."""
    if np.any(multiplier < 0):
        raise ValueError("Negative quality price")
    residual = cost.copy()
    for i, t in enumerate(multiplier):
        residual -= t * x[:, :, i]
    ids = np.argmin(residual, axis=1)
    return float(multiplier @ target + residual[np.arange(len(ids)), ids].mean()), ids


def envelope(x, cost, target, kind="conditional", tol=1e-8, max_iter=500):
    """Solve a small master LP and use the exact best response as a separation oracle.

    At least one mixture of common actions must be feasible. Include a reference arm
    attaining the target when estimating a necessary budget, not an imaginary free action.
    """
    x, cost, target = map(lambda z: np.asarray(z, "d"), (x, cost, target))
    if (
        x.ndim != 3
        or cost.shape != x.shape[:2]
        or min(x.shape) < 1
        or target.shape != (x.shape[2],)
        or not all(np.isfinite(v).all() for v in (x, cost, target))
        or np.any(cost < 0)
        or kind not in ("conditional", "static")
        or not 0 < tol < np.inf
        or max_iter <= 0
    ):
        raise ValueError("Malformed quality-cost instance")
    n, m, d = x.shape
    actions = [np.full(n, j, dtype=np.int32) for j in range(m)]
    metrics = list(x.mean(axis=0))
    bills = list(cost.mean(axis=0))
    row = np.arange(n)
    for it in range(max_iter):
        count = len(bills)
        master = linprog(
            np.asarray(bills),
            A_ub=-np.array(metrics).T,
            b_ub=-target,
            A_eq=np.ones((1, count)),
            b_eq=[1.0],
            method="highs",
            options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
        )
        if not master.success:
            raise ValueError("No feasible starting mixture. " + master.message)
        z = np.maximum(0, -master.ineqlin.marginals)
        if kind == "conditional":
            lower, chosen = prices(x, cost, target, z)
        else:
            c = np.array(bills) - np.array(metrics) @ z
            lower = float(z @ target + c.min())
        sel = np.flatnonzero(master.x > 0)
        prob = master.x[sel]
        achieved = prob @ np.array(metrics)[sel]
        if (
            abs(prob.sum() - 1) > 2e-8
            or np.any(achieved < target - 2e-8)
            or lower > master.fun + 2e-8
        ):
            raise ArithmeticError("Inconsistent primal and dual solutions")
        if master.fun - lower <= tol or kind == "static":
            return Frontier(
                lower,
                float(master.fun),
                z,
                achieved,
                np.stack([actions[j] for j in sel]),
                prob,
                it + 1,
            )
        actions.append(chosen.astype(np.int32))
        metrics.append(x[row, chosen].mean(0))
        bills.append(cost[row, chosen].mean())
    raise ArithmeticError(f"Unclosed gap {master.fun - lower}")


def observed(x, label, mask=None):
    """Quality metrics for a common query distribution, optionally with a subset floor."""
    x = np.asarray(x, "d")
    if x.ndim != 3 or x.shape[-1] < 2:
        raise ValueError("Use trial by action by metric")
    v = x[:, :, :2]
    if mask is not None:
        m = np.asarray(mask)
        if m.shape != (len(x),) or m.dtype != bool or not m.any():
            raise ValueError("Invalid subset")
        v = np.concatenate([v, v[:, :, 1:2] * (m / m.mean())[:, None, None]], axis=2)
    if not isinstance(label, (int, np.integer)) or not -v.shape[1] <= label < v.shape[1]:
        raise ValueError("Missing benchmark action")
    return v, v[:, label].mean(0)
