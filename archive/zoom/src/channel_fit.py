"""Propose conditional action probabilities and loss prices. Verification is separate."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .channel import SCALE, coefficients


@dataclass(frozen=True)
class Sample:
    signal: np.ndarray
    weights: np.ndarray
    loss: np.ndarray
    limit: np.ndarray
    groups: tuple
    local: tuple


def sample(cases, view, counts):
    rows = coefficients(cases, view)
    signal = np.asarray([u for u, n, t in rows], int)
    prob = np.asarray([n for u, n, t in rows], float) / counts[0]
    loss = np.asarray([row for u, n, row in rows], float) / SCALE
    limit = np.r_[0.0, np.array(counts, dtype=float) / (100.0 * counts[0])]
    _, start = np.unique(signal, return_index=True)
    windows = tuple(slice(i, j) for i, j in zip(start, [*start[1:], len(rows)], strict=True))
    local = tuple(prob[g] / prob[g].sum() for g in windows)
    if not np.isclose(prob.sum(), 1) or np.any(prob <= 0) or not np.isfinite(loss).all():
        raise ValueError("Invalid response table")
    return Sample(signal, prob, loss, limit, windows, local)


def normalize(p, floor=0.0):
    q = np.maximum(floor, p)
    return q / q.sum(axis=-1, keepdims=True)


def polish(v, w, x, tol=2e-10):
    """Newton updates on a face of a tiny simplex. Check every inactive action too."""
    x = normalize(x, 1e-30)
    for _ in range(50):
        z = v @ x
        b = v / z[:, None]
        t = w @ b
        if t.max() - 1 <= tol:
            break
        j = t.argmax()
        active = np.flatnonzero((x > 1e-13) | (np.arange(len(x)) == j))
        m = x.argmax()
        keep = active[active != m]
        if len(keep) == 0:
            break
        delta = b[:, keep] - b[:, [m]]
        g = t[keep] - t[m]
        h = delta.T @ (w[:, None] * delta)
        step = np.zeros_like(x)
        try:
            step[keep] = np.linalg.solve(h, g)
        except np.linalg.LinAlgError:
            step[keep] = np.linalg.lstsq(h, g, rcond=1e-12)[0]
        step[m] = -step.sum()
        negative = step < 0
        if not negative.any() or t @ step <= 0 or np.min(x[negative] / -step[negative]) < 1e-8:
            # Add the best single atom. Its directional derivative is positive.
            step = -x.copy()
            step[j] += 1
            negative = step < 0
        size = min(1.0, float(np.min(x[negative] / -step[negative])))
        if not size > 0:
            break
        for _ in range(45):
            changed = normalize(x + size * step, 1e-30)
            improvement = w @ np.log((v @ changed) / z)
            if improvement >= 1e-4 * size * (t @ step) - 2e-15:
                x = changed
                break
            size *= 0.5
        else:
            break
    return x


def inner(v, w, prior):
    if min(v.shape) < 1 or len(w) != len(v) or np.min(v) < 0 or not np.all(np.max(v, 1) > 0):
        raise ValueError("Invalid exponential table")
    x = normalize(np.array(prior, dtype=float), 1e-5)

    def f(u):
        z = np.maximum(v @ u, 1e-150)
        return -float(np.log(z) @ w), -(w / z) @ v

    for _ in range(3):
        x = normalize(x * (-f(x)[1]), 1e-9)
    result = minimize(
        f,
        x,
        method="SLSQP",
        jac=True,
        constraints=[
            {"type": "eq", "fun": lambda v: v.sum() - 1.0, "jac": lambda v: np.ones_like(v)}
        ],
        bounds=[(1e-14, 1)] * len(x),
        options={"ftol": 2e-14, "maxiter": 100},
    )
    trial = result.x
    if not np.isfinite(trial).all() or f(trial)[0] > f(x)[0]:
        trial = x
    return polish(v, w, trial)


def attempt(data, budget, initial=None):
    if budget <= 0 or not np.isfinite(budget):
        raise ValueError("Use a positive allowance")
    bound = data.limit.copy()
    bound[0] = budget
    scale = np.array([0.25, 1.0, 1.0, 1.0 / np.sqrt(100 * bound[3]), 1.0 / np.sqrt(100 * bound[4])])
    guess = np.ones((len(data.groups), data.loss.shape[1])) / data.loss.shape[1]

    def state(prices):
        cost = data.loss @ prices
        shift = cost.min(1)
        v = np.exp(np.maximum(-675.0, shift[:, None] - cost))
        response = np.empty_like(v)
        z = np.empty(len(v))
        err = 0.0
        for j, (g, w) in enumerate(zip(data.groups, data.local, strict=True)):
            x = inner(v[g], w, guess[j])
            guess[j] = x
            d = v[g] @ x
            err += data.weights[g].sum() * np.log(max(1.0, float(((w / d) @ v[g]).max())))
            response[g] = v[g] * x / d[:, None]
            z[g] = shift[g] - np.log(d)
        value = data.weights @ z - prices @ bound
        mean = np.einsum("i,ij,ijk->k", data.weights, response, data.loss)
        return value, mean, err, response

    def objective(x):
        val, mean, _, _ = state(x * scale)
        return -float(val), scale * (bound - mean)

    price0 = np.array([0.18, 1.0, 0.8, 1.0, 1.0]) if initial is None else np.asarray(initial)
    opt = minimize(
        objective,
        price0 / scale,
        method="L-BFGS-B",
        jac=True,
        bounds=[(0, None)] * len(scale),
        options={"ftol": 5e-15, "gtol": 1e-11, "maxiter": 200, "maxls": 40},
    )
    price = opt.x * scale
    value, mean, err, response = state(price)
    return dict(
        prices=price,
        upper=normalize(response),
        trial=guess,
        value=float(value),
        correction=float(err),
        mean=mean,
        excess=mean - bound,
        steps=int(opt.nit),
        calls=int(opt.nfev),
        status=int(opt.status),
    )


def propose(data, budget, initial=None):
    """Retry a numerical stall. Even the winning proposal needs an independent check."""

    def miss(r):
        return (
            np.max(np.maximum(0, r["excess"]))
            + np.abs(r["prices"] * r["excess"]).sum()
            + r["correction"]
        )

    chosen = attempt(data, budget, initial)
    calls = chosen["calls"]
    steps = chosen["steps"]
    runs = 1
    for new in (np.ones(5), np.array([0.42, 0.5, 0.5, 0.5, 0.5])):
        if miss(chosen) < 1e-6:
            break
        other = attempt(data, budget, new)
        calls += other["calls"]
        steps += other["steps"]
        runs += 1
        if miss(other) < miss(chosen):
            chosen = other
    return dict(chosen, steps=steps, calls=calls, runs=runs)
