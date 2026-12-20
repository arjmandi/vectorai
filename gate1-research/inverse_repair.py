"""Finite public-vector proposals driven by full contextual residuals. Writer only."""

from time import perf_counter as clock

import numpy as np
from inverse_vjp import adjoint, best_changes
from surface_public import context, embeddings


def order(residual, width=32):
    if residual.ndim != 2 or len(residual) == 0 or width <= 0:
        raise ValueError("Empty or invalid residual")
    error = (residual * residual).sum(1, dtype="f8")
    if not np.isfinite(error).all():
        raise ValueError("Nonfinite residual")
    rank = np.argsort(-error, kind="stable")
    n = min(width, int((error > 0).sum()))
    if n == 0:
        return rank[:0], []
    z = np.r_[error[rank], 0.0]
    gap = int(np.argmax(z[:n] / np.maximum(z[1 : n + 1], 1.0e-12))) + 1
    lengths = list(dict.fromkeys([gap, *(2**j for j in range(n.bit_length())), n]))
    return rank[:n], lengths


def trial(h, m, p, current, y, kind, width):
    v = embeddings(m)
    residual = h - y
    rows, lengths = order(residual, width)
    if kind == "adjoint":
        update, check = adjoint(m, v[current], h)
        if not np.array_equal(check, y):
            raise ValueError("Differentiable forward pass differs from reference")
    elif kind == "linear":
        update = residual @ p["inverse"]
    else:
        raise ValueError("Unregistered proposal")
    other = best_changes(v, current, update, rows, 1)[:, 0]
    best = float(np.sum(residual * residual, dtype="f8"))
    winner, current_y = current, y
    selected = 0
    costs = []
    for k in lengths:
        candidate = current.copy()
        candidate[rows[:k]] = other[:k]
        pred = context(m, v[candidate])
        sq = float(np.sum((h - pred) ** 2, dtype="f8"))
        if not np.isfinite(sq):
            raise ValueError("Nonfinite candidate loss")
        costs.append((k, sq))
        if sq < best:
            selected, best, winner, current_y = k, sq, candidate, pred
            if sq == 0.0:
                break
    return winner, current_y, dict(proposals=costs, best=best, accepted=selected, rows=len(rows))


def solve(h, m, p, start, kind="adjoint", width=32, steps=6):
    if len(start) != len(h) or steps < 0:
        raise ValueError("Invalid input shape or budget")
    t = clock()
    current = start.copy()
    y = context(m, embeddings(m)[current])
    history = []
    init = float(np.sum((h - y) ** 2, dtype="f8"))
    loss = init
    for _ in range(steps):
        if loss == 0.0:
            break
        current, y, s = trial(h, m, p, current, y, kind, width)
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
