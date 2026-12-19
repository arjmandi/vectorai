"""Cheapest evidence stage available at the largest unfinished upper bound."""

import numpy as np


def solve(prior, first, second):
    """Call first(i) -> (correction, escalate, payload). second(i) -> (correction,payload)."""
    scores = np.asarray(prior, "d").copy()
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Invalid prior")
    state = np.zeros(len(scores), int)
    payload = [None] * len(scores)
    low = high = 0
    while True:
        j = int(np.argmax(scores))
        if state[j] == 2:
            return j, payload[j], low, high
        if not state[j]:
            value, upgrade, result = first(j)
            low += 1
            state[j] = 1 if upgrade else 2
        else:
            value, result = second(j)
            high += 1
            state[j] = 2
        if not np.isfinite(value) or value > 0:
            raise ValueError("Bound violation")
        scores[j] += value
        payload[j] = result


def replay(prior, small, large, use):
    """Offline identity for the reveal counts, including stable ties."""
    if not (np.all(small <= 0) and np.all(large <= 0) and np.isfinite(prior + small + large).all()):
        raise ValueError("Illegal corrections")
    mid = prior + small
    scores = mid + np.where(use, large, 0.0)
    win = scores.argmax(1)
    final = scores[np.arange(len(win)), win, None]

    def competitive(bound):
        return (bound > final) | (
            (bound == final) & (np.arange(bound.shape[1])[None, :] <= win[:, None])
        )

    return win, competitive(prior).sum(1), (competitive(mid) & use).sum(1)
