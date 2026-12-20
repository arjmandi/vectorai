"""Forward-checked inverse. Search displacement subsets before changing the gradient."""

from time import perf_counter as clock

import numpy as np
from inverse_repair import order
from inverse_vjp import adjoint, best_changes
from surface_public import context, embeddings


def row_sse(h, y):
    if h.ndim != 2 or h.shape != y.shape:
        raise ValueError("Invalid reconstruction")
    values = np.sum((h - y) ** 2, axis=1, dtype="f8")
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite residual")
    return values


def masks(rows, before, after, policy):
    """The all-row trial is measured separately, then filtered or scanned."""
    if policy not in ("filter", "prefix", "both"):
        raise ValueError("Unknown search")
    if policy != "prefix":
        keep = rows[after[rows] < before[rows]]
        if 0 < len(keep) < len(rows):
            yield "filter", keep
    if policy != "filter":
        for k in range(1, len(rows)):
            yield "prefix", rows[:k]


def step(h, m, p, current, y, kind, width, policy):
    v = embeddings(m)
    residual = h - y
    rows, _ = order(residual, width)
    if kind == "adjoint":
        update, check = adjoint(m, v[current], h)
        if not np.array_equal(check, y):
            raise ValueError("Forward mismatch")
    elif kind == "linear":
        update = residual @ p["inverse"]
    else:
        raise ValueError("Unknown proposal")
    test = current.copy()
    test[rows] = best_changes(v, current, update, rows, 1)[:, 0]
    trial = context(m, v[test])
    before, after = row_sse(h, y), row_sse(h, trial)
    best, saved, obs, method, count = float(before.sum()), current, y, "none", 0
    trace = []

    def evaluate(key, sites, candidate, pred):
        nonlocal best, saved, obs, method, count
        loss = float(row_sse(h, pred).sum())
        trace.append((key, len(sites), loss))
        if loss < best:
            best, saved, obs, method, count = loss, candidate, pred, key, len(sites)

    evaluate("all", rows, test, trial)
    for key, sites in masks(rows, before, after, policy):
        if best == 0.0:
            break
        candidate = current.copy()
        candidate[sites] = test[sites]
        evaluate(key, sites, candidate, context(m, v[candidate]))
    return saved, obs, dict(accepted=count, method=method, proposals=trace, best=best)


def optimize(h, m, p, start, kind="adjoint", width=32, steps=6, policy="both"):
    if not len(start) or len(start) != len(h) or steps < 0 or width <= 0:
        raise ValueError("Invalid input shape or budget")
    t = clock()
    current = start.copy()
    y = context(m, embeddings(m)[current])
    history = []
    init = loss = float(row_sse(h, y).sum())
    for _ in range(steps):
        if loss == 0.0:
            break
        current, y, s = step(h, m, p, current, y, kind, width, policy)
        history.append(s)
        if not s["accepted"]:
            break
        if not s["best"] < loss:
            raise ValueError("Nondecreasing move")
        loss = s["best"]
    return current, dict(
        initial_sse=init,
        final_sse=loss,
        attempts=history,
        calls=1 + sum(len(s["proposals"]) for s in history),
        backward=len(history) if kind == "adjoint" else 0,
        seconds=clock() - t,
    )
