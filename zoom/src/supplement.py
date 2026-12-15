"""Conditional follow-up checks with a fixed, exact leading answer."""

from dataclasses import dataclass

import numpy as np

from .interleave import solve
from .suggestions import score, top


@dataclass(frozen=True)
class Agenda:
    order: np.ndarray
    conditional: np.ndarray
    risk: np.ndarray
    spill: np.ndarray
    gap: np.ndarray


def agenda(b, y, limit, strength=0.75, fallback=-1.25, targets=(3, 5)):
    """Input contains correction columns **only** for addresses already inspected."""
    depth = y.shape[1]
    if (
        b.ndim != 2
        or y.ndim != 2
        or len(y) != len(b)
        or depth < 1
        or depth > b.shape[1]
        or not np.isfinite(b).all()
        or not np.isfinite(y).all()
        or not np.isfinite(limit)
        or not (limit >= 0 and 0 <= strength <= 2 and -limit <= fallback <= 0)
        or (y < -limit).any()
        or (y > 0).any()
        or (np.diff(b, axis=1) > 0).any()
    ):
        raise ValueError("Check prior and observed corrections")
    known = b[:, :depth] + y
    best = known.max(1, keepdims=True)
    if depth < b.shape[1] and np.any(best[:, 0] < b[:, depth]):
        raise ValueError("First answer still uncertain")
    a = np.exp(known - best)
    u = np.exp(b[:, depth:] - best)
    plan = solve(a, u, np.exp(-limit), targets)
    unseen = u.sum(1)
    spill = unseen / (a.sum(1) + unseen)
    gap = u[:, 0] if u.shape[1] else np.zeros(len(y))
    direct = b.astype("d") + strength * fallback
    direct[:, :depth] = b[:, :depth] + strength * y
    conditional = top(direct, known.argmax(1))
    return Agenda(plan.order, conditional, plan.loss, spill, gap)


def continue_reading(prior, verify, settings, policy, targets=(3, 5)):
    """Batched service. Verify receives row IDs and one address per still active question."""
    b = np.asarray(prior, "d")
    n, m = b.shape
    if not m or not np.isfinite(b).all() or (np.diff(b, axis=1) > 0).any():
        raise ValueError("Need a finite descending shortlist")
    obs = np.zeros((n, m, 8), "f")
    corrections = np.empty_like(b)
    open_rows = np.arange(n)
    answer = np.empty((n, m), int)
    counts = np.zeros(n, int)
    first = np.zeros(n, int)
    risks = np.zeros(n)
    for k in range(m):
        rows = open_rows
        if not len(rows):
            break
        payload = verify(rows, k)
        if payload.shape != (len(rows), 8) or not np.isfinite(payload).all():
            raise ValueError("Invalid verifier payload")
        obs[rows, k] = payload
        corrections[rows, k] = score(obs[rows, k], settings)
        best = (b[rows, : k + 1] + corrections[rows, : k + 1]).max(1)
        ready = rows[best >= b[rows, k + 1]] if k + 1 < m else rows
        first[ready] = np.where(first[ready] > 0, first[ready], k + 1)
        if len(ready):
            viewed = corrections[ready, : k + 1]
            method = policy["signal"]
            threshold = policy["threshold"]
            plan = agenda(b[ready], viewed, settings["limit"], targets=targets)
            chosen = plan.order if policy["ordering"] == "robust" else plan.conditional
            if method == "extra":
                allowed = (k + 1 - first[ready]) >= threshold
            elif method in ("risk", "spill", "gap"):
                allowed = getattr(plan, method) <= threshold + 1.0e-13
            else:
                raise ValueError("Unknown stopping rule")
            if k + 1 == m:
                allowed[:] = True
            done = ready[allowed]
            answer[done] = chosen[allowed]
            risks[done] = plan.risk[allowed]
            counts[done] = k + 1
        open_rows = rows[counts[rows] == 0]
    assert (counts >= first).all() and (first > 0).all()
    return answer, counts, obs[np.arange(n), answer[:, 0]], risks


def practical(prior, verify, settings, policy, strength=0.75, fallback=-1.25):
    """Vectorized direct route. Same prefix stopping thresholds, no dynamic program."""
    b = np.asarray(prior, "d")
    n, m = b.shape
    method = policy["signal"]
    cut = policy["threshold"]
    if (
        m < 1
        or policy["ordering"] != "direct"
        or method not in ("gap", "spill", "extra")
        or not np.isfinite(b).all()
        or (np.diff(b, axis=1) > 0).any()
        or not np.isfinite(cut)
        or cut < 0
    ):
        raise ValueError("Invalid policy or shortlist")
    obs = np.zeros((n, m, 8), "f")
    corrections = np.full_like(b, fallback)
    rows = np.arange(n)
    counts = np.zeros(n, int)
    first = np.zeros(n, int)
    best = np.full(n, -np.inf)
    winner = np.zeros(n, int)
    for k in range(m):
        if not len(rows):
            break
        payload = verify(rows, k)
        if payload.shape != (len(rows), 8) or not np.isfinite(payload).all():
            raise ValueError("Malformed answer")
        obs[rows, k] = payload
        corrections[rows, k] = score(obs[rows, k], settings)
        z = b[rows, k] + corrections[rows, k]
        winner[rows[z > best[rows]]] = k
        best[rows] = np.maximum(best[rows], z)
        ready = rows[best[rows] >= b[rows, k + 1]] if k + 1 < m else rows
        first[ready] = np.where(first[ready] > 0, first[ready], k + 1)
        if k + 1 == m:
            counts[rows] = m
            break
        if not len(ready):
            continue
        if method == "gap":
            keep = np.exp(b[ready, k + 1] - best[ready]) <= cut + 1.0e-13
        elif method == "spill":
            shifted = b[ready] - best[ready, None]
            covered = np.exp(shifted[:, : k + 1] + corrections[ready, : k + 1]).sum(1)
            other = np.exp(shifted[:, k + 1 :]).sum(1)
            keep = other / (covered + other) <= cut + 1.0e-13
        else:
            keep = k + 1 - first[ready] >= cut
        counts[ready[keep]] = k + 1
        rows = rows[counts[rows] == 0]
    assert (counts > 0).all() and (winner < counts).all()
    return top(b + strength * corrections, winner), counts, obs[np.arange(n), winner]
