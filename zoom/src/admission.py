"""Continuous opportunity costs for a nested extract. Exact hard caps after rounding."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .overview import BUDGETS


@dataclass
class Prices:
    penalty: np.ndarray
    price: np.ndarray
    slack: np.ndarray
    error: float
    steps: int
    objective: float


def state(u, w, target, tau, price):
    """The states are 'both future views', 'last only' and 'never'."""
    net = u - w[:, None] * price
    h = np.column_stack([net.sum(1), net[:, 1], np.zeros(len(u))])
    mx = h.max(1, keepdims=True)
    raw = np.exp((h - mx) / tau)
    part = raw.sum(1, keepdims=True)
    p = raw / part
    logZ = mx[:, 0] + tau * np.log(part[:, 0])
    use = np.column_stack([p[:, 0], p[:, 0] + p[:, 1]])
    grad = target - w @ use
    value = price @ target + logZ.sum()
    return value, grad, h[:, 0] - logZ


def prices(utility, length, budget=(112.0, 224.0), temperature=0.13, mode="dual", steps=200):
    """Return regret from forcing an early display, in standardized utility units."""
    u = np.asarray(utility, dtype="d")
    w = np.asarray(length, dtype="d") / 20.0
    target = np.asarray(budget, dtype="d") / 20.0
    tau = temperature
    if (
        u.shape != (len(w), 2)
        or w.ndim != 1
        or not len(w)
        or target.shape != (2,)
        or np.any(target <= 0)
        or tau <= 0
        or np.any(w <= 0)
        or not np.isfinite(u).all()
        or not np.isfinite(w).all()
        or not np.isfinite(target).all()
    ):
        raise ValueError("Invalid future budget")

    def at(x):
        return state(u, w, target, tau, x)[:2]

    x = np.array([0.5, 0.5])
    if mode == "dual":
        z = minimize(
            at,
            x,
            method="L-BFGS-B",
            jac=True,
            bounds=[(0, None), (0, None)],
            options=dict(maxiter=steps, ftol=1.0e-13, gtol=1.0e-8),
        )
        x = z.x
        used = z.nit
    elif mode == "gradient":
        # Projected descent with Armijo backtracking, using the same analytic gradient.
        step = 1.0
        used = 0
        for iteration in range(1, steps + 1):
            used = iteration
            v, g = at(x)
            if np.linalg.norm(np.minimum(x, g), ord=np.inf) < 1e-7:
                break
            step *= 1.6
            while True:
                cand = np.maximum(0.0, x - step * g)
                if at(cand)[0] <= v + 0.1 * g @ (cand - x) + 1.0e-14 or step < 1.0e-14:
                    break
                step *= 0.5
            x = cand
    else:
        raise ValueError(mode)
    v, g, penalty = state(u, w, target, tau, x)
    err = np.linalg.norm(np.minimum(x, g), ord=np.inf)
    return Prices(penalty, x, g * 20.0, float(err), used, float(v))


def standardized(x):
    delta = np.quantile(x, 0.95) - np.quantile(x, 0.25)
    return (x - np.quantile(x, 0.25)) / max(delta, 1.0e-6)


def admission(f, temperature=0.13, mode="dual", steps=200):
    key = (temperature, mode, steps)
    memo = f.setdefault("dual_cache", {})
    if key not in memo:
        lens = f["lens"]
        values = f["first_joint"][:, 1:] * (lens[:, None] + 5.0) ** 0.77
        u = np.column_stack([standardized(c) for c in values.T])
        memo[key] = prices(u, lens, temperature=temperature, mode=mode, steps=steps)
    return memo[key]


def choose(
    model,
    f,
    power=0.75,
    strength=0.15,
    temperature=0.13,
    div=0.0,
    at_last=0.0,
    mode="dual",
    steps=200,
    kind="progressive",
    caps=BUDGETS,
):
    """Use a frozen forecast of future regret to choose actual complete sentences."""
    lens = f["lens"]
    indices = np.arange(len(lens))
    if kind not in ["progressive", "rewrite", "forward", "bank", "bank_nested"]:
        raise ValueError(kind)
    if strength and kind != "progressive":
        raise ValueError("Only early commitments have a continuous price")
    price = admission(f, temperature, mode, steps) if strength else None
    opened = set()

    def view(level, prior, allowed=None):
        seq = list(prior)
        cost = int(lens[seq].sum())
        unique = int(lens[list(opened)].sum())
        while True:
            ok = lens + cost <= caps[level]
            ok[seq] = False
            if allowed is not None:
                ok &= np.isin(indices, allowed)
            if kind == "forward":
                ok &= (lens + unique <= BUDGETS[-1]) | np.isin(indices, list(opened))
            ids = np.flatnonzero(ok)
            if not len(ids):
                break
            u = model.values(f, level, seq)
            if level:
                u = u * (lens + 5.0) ** 0.77 / lens**power
            if div and seq:
                u = u - div * u.max() * f["sim"][:, seq].max(1)
            if price and level == 0:
                u = standardized(u) + strength * price.penalty
            if price and level == 1 and at_last:
                last = (
                    standardized(f["first_joint"][:, 2] * (lens + 5.0) ** 0.77)
                    - price.price[1] * lens / 20.0
                )
                u = standardized(u) - at_last * temperature * np.logaddexp(0.0, -last / temperature)
            j = int(ids[u[ids].argmax()])
            seq.append(j)
            cost += int(lens[j])
            if j not in opened:
                opened.add(j)
                unique += int(lens[j])
            if not level:
                break
        return sorted(seq)

    if kind.startswith("bank"):
        last = view(2, [])
        first = view(0, [], last)
        mid = view(1, first if kind.endswith("nested") else [], last)
    else:
        first = view(0, [])
        mid = view(1, first if kind == "progressive" else [])
        last = view(2, mid if kind == "progressive" else [])
    paths = [first, mid, last]
    if kind in ["bank_nested", "progressive"]:
        assert set(first) <= set(mid) <= set(last)
    if kind != "rewrite":
        assert lens[list(opened)].sum() <= BUDGETS[-1]
    return paths
