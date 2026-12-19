"""Nested schedules after arbitrary observed replies. Training and evaluation stay outside."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from .rank_forecast import observations, opening


def header(a, first):
    """Move the actual incumbent to the opening slot. Keep remaining candidates stable."""
    n, m = first.size, a["prior"].shape[1]
    order = opening(a)
    out = np.column_stack([first, order[order != first[:, None]].reshape(n, m - 1)])
    return out


def candidate(a, j, answer, model):
    row, site, x = observations(a, header(a, j), answer[:, :5])
    score = model.predict(x, prediction_type="RawFormulaVal", thread_count=2)
    result = np.zeros_like(a["prior"], "d")
    result[row, site] = expit(score)
    return result


def strength(p, answer):
    # Preserve the teacher arithmetic for a full answer.
    return p + 1.5 * (answer[..., 2] - 0.5 * answer[..., 3])


def initial(a):
    return a["prior"] + 2 * a["head"][:, :, 2]


def threshold(a, current, gamma):
    return expit(initial(a) - gamma * current[:, None])


def steps(order, value, k, same=False):
    """Merge rowwise orders into a global prefix, resolving ties by row, then local order."""
    n, m = order.shape
    if (
        not 1 <= k <= m
        or order.dtype.kind not in "ui"
        or np.any(np.sort(order, axis=1) != np.arange(m))
        or value.shape != (n, m)
        or not np.isfinite(value).all()
        or np.any(np.diff(value[:, k:], axis=1) > 0)
    ):
        raise ValueError("Check causal ordering")
    step = np.zeros_like(order, dtype="i")
    rem = order[:, k:]
    if same:
        step[np.arange(n)[:, None], rem] = np.arange(1, m - k + 1)
    else:
        q = np.argsort(-value[:, k:].ravel(), kind="stable")
        ix = np.empty_like(q, dtype="i")
        ix[q] = np.arange(1, len(q) + 1)
        step[np.arange(n)[:, None], rem] = ix.reshape(n, m - k)
    return step


def proposed(y, first):
    n, m = y.shape
    if first.shape != (n,) or not np.isfinite(y).all() or np.min(first) < 0 or np.max(first) >= m:
        raise ValueError("Check priority and opening")
    p = np.asarray(y, dtype="d").copy()
    p[np.arange(n), first] = np.inf
    seq = np.argsort(-p, axis=1, kind="stable")
    values = np.take_along_axis(y, seq, axis=1)
    return seq, values


def tie_break(urgency, rows, depth, cut):
    """A cutoff is (value, global query index, within-query step), in that order."""
    val, row, j = cut
    return (urgency > val) | ((urgency == val) & ((rows < row) | ((rows == row) & (depth <= j))))


@dataclass
class Trace:
    order: np.ndarray
    offer: np.ndarray
    scores: np.ndarray
    paid: np.ndarray


def trace(a, ask, model=None, gamma=None, k=1, cut=None, rows=None):
    """Generate an implicit path, stopping each row before any unaffordable inspection."""
    n, m = a["prior"].shape
    if (model is None) == (gamma is None) or not 1 <= k < m:
        raise ValueError("One forecast required")
    if rows is None:
        rows = np.arange(n)
    if len(rows) != n:
        raise ValueError("Bad global identifiers")
    first = opening(a)[:, 0]
    order = np.full((n, m), -1, "i")
    offers = np.zeros((n, m), "d")
    priority = np.full((n, m), np.inf)
    paid = np.zeros((n, m), bool)
    scores = np.full((n, m), -np.inf)
    observations_ = np.zeros((n, 5), "f")
    winner = np.full(n, -1, "i")
    active = np.arange(n)
    for h in range(m):
        if h:
            q = np.where(paid[active], -np.inf, priority[active])
            position = q.argmax(1)
            weight = q[np.arange(len(active)), position]
            if h >= k and cut is not None:
                keep = tie_break(weight, rows[active], h, cut)
                active = active[keep]
                position = position[keep]
                weight = weight[keep]
                if not len(active):
                    break
            offers[active, h] = weight
        else:
            position = first
        if paid[active, position].any():
            raise ArithmeticError("Duplicate purchase")
        order[active, h] = position
        ans = ask(active, position)
        if ans.shape != (len(active), 5) or ans.dtype != np.float32 or not np.isfinite(ans).all():
            raise ValueError("Expected five float32 response values")
        paid[active, position] = True
        scores[active, position] = strength(a["prior"][active, position], ans)
        best = scores[active].argmax(1)
        updated = best != winner[active]
        if h + 1 == m or not updated.any():
            continue
        i = active[updated]
        winner[i] = best[updated]
        observations_[i] = ans[updated]
        partial = {
            key: a[key][i]
            for key in (
                "prior",
                "head",
                "lengths",
                "question",
                "lead",
                "initial",
                "last",
                "starts",
                "ends",
            )
        }
        if model is not None:
            v = candidate(partial, winner[i], observations_[i], model)
        else:
            v = threshold(partial, scores[i, winner[i]], gamma)
        priority[i] = np.minimum(priority[i], v)
    if not np.all(paid.sum(1) >= k):
        raise ArithmeticError("Missing compulsory answers")
    return Trace(order, offers, scores, paid)
