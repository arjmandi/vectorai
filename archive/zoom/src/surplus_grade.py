"""Causal traces are immutable. Compare with all independent randomizations at matched cost."""

import numpy as np

from .surplus_run import validate


def summary(display, credit, cost):
    paid = validate(display)
    n, m, k = display.shape
    if (
        credit.shape != paid.shape
        or credit.min() < 0
        or credit.max() > 1
        or not np.isfinite(credit).all()
        or cost.shape != (n, m, k, 3)
        or np.any(cost[..., 0] <= 0)
        or not np.isfinite(cost).all()
        or np.any(cost < 0)
    ):
        raise ValueError("Check outcomes and call times")
    at = np.maximum(display, 0)
    grades = np.take_along_axis(credit, at, 2)
    start = paid.argmax(2)
    rest = np.take_along_axis(grades, start[:, :, None], 2)[:, :, 0]
    initial = rest.copy()
    fall = np.zeros((n, m), bool)
    gain = fall.copy()
    for b in range(k):
        new = np.where(paid[:, :, b], grades[:, :, b], rest)
        fall |= new < rest
        gain |= new > rest
        rest = new
    seconds, words, generated = (cost * paid[:, :, :, None]).sum(2).transpose(2, 0, 1)
    available = np.where(paid, credit, -np.inf).max(2)
    if np.any(available < rest):
        raise ArithmeticError("Displayed answer not available")
    result = dict(
        f1=rest,
        first=initial,
        available=available,
        loss=available - rest,
        falls=fall,
        rises=gain,
        better=rest > initial,
        worse=rest < initial,
        calls=paid.sum(2),
        seconds=seconds,
        prompt=words,
        generated=generated,
        first_paid=paid[:, :, 0],
        middle_paid=paid[:, :, 1],
        last_paid=paid[:, :, -1],
        all_paid=paid.all(2),
    )
    return {k: v.mean(1) for k, v in result.items()}


def frontier(fee, value, budget):
    """Exact two-constraint LP by endpoints, including coincident and dominated actions."""
    c, z = np.asarray(fee, float), np.asarray(value, float)
    if (
        c.ndim != 2
        or c.shape != z.shape
        or not len(c)
        or not c.shape[1]
        or not np.isfinite(c + z).all()
    ):
        raise ValueError("Invalid reference menu")
    t = np.broadcast_to(budget, (len(c),))
    if not np.isfinite(t).all():
        raise ValueError("Nonfinite cap")
    if np.any(t < c.min(1) - 1e-10):
        raise ValueError("No feasible mixture")
    t = np.maximum(t, c.min(1))
    u = np.where(c <= t[:, None], z, -np.inf)
    i = np.arange(len(t))
    x = u.argmax(1)
    y = x.copy()
    alpha = np.zeros(len(t))
    best = u[i, x].copy()
    for a in range(c.shape[1]):
        left = c[:, a]
        room = t - left
        for b in range(c.shape[1]):
            if a == b:
                continue
            right = c[:, b]
            hit = (room > 0) & (t < right)
            if not hit.any():
                continue
            weight = np.divide(room, right - left, out=np.zeros_like(t), where=hit)
            level = z[:, a] + weight * (z[:, b] - z[:, a])
            take = hit & (level > best)
            x[take], y[take] = a, b
            alpha[take], best[take] = weight[take], level[take]
    if np.any((1 - alpha) * c[i, x] + alpha * c[i, y] > t + 1.0e-9) or not np.allclose(
        best, (1 - alpha) * z[i, x] + alpha * z[i, y]
    ):
        raise ArithmeticError("Infeasible fixed comparison")
    return best, x, y, alpha


def tied(record, keys, time):
    fee = np.array([[record[k]["seconds"].mean() for k in keys]])
    grade = np.array([[record[k]["f1"].mean() for k in keys]])
    h, i, j, w = frontier(fee, grade, time)
    return dict(bound=h[0], left=keys[i[0]], right=keys[j[0]], share=w[0])


def minimum(record, keys, goal):
    grade = np.array([[record[k]["f1"].mean() for k in keys]])
    fee = np.array([[record[k]["seconds"].mean() for k in keys]])
    h, i, j, w = frontier(-grade, -fee, -goal)
    return dict(seconds=-h[0], left=keys[i[0]], right=keys[j[0]], share=w[0])


def normalizer(work, draws=20_000):
    works, groups, counts = np.unique(work, return_inverse=True, return_counts=True)
    if len(works) != 19:
        raise ValueError("Expected 19 books")
    rng = np.random.default_rng(674382)
    resamples = rng.integers(0, len(counts), size=(draws, len(counts)))
    amount = np.zeros((draws + 1, len(counts)))
    amount[0] = 1.0
    np.add.at(amount, (np.arange(1, draws + 1)[:, None], resamples), 1.0)
    scale = amount / (amount @ counts)[:, None]

    def average(data):
        x = np.asarray(data, float)
        if x.shape[0] != len(groups) or x.ndim not in (1, 2) or not np.isfinite(x).all():
            raise ValueError("Missing or repeated question")
        total = np.zeros((len(counts), *x.shape[1:]))
        np.add.at(total, groups, x)
        v = scale @ total
        np.testing.assert_allclose(v[0], x.mean(axis=0), atol=1.0e-11, rtol=0.0)
        return v

    return average


def limits(x):
    low, high, a, b = np.quantile(x[1:], [0.025, 0.975, 0.0025, 0.9975])
    return dict(delta=x[0], lo=low, hi=high, lo10=a, hi10=b)
