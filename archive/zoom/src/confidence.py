"""Simultaneous prefix calibration against a fixed exhaustive decision."""

import math

import numpy as np

from .read import GAP, LENGTH, NULL, SCORE, SIZE, TRUNC


def decisions(prior, obs, scale=1.5):
    raw = obs[:, :, SCORE] - 0.5 * obs[:, :, NULL]
    s = prior + scale * raw
    return np.column_stack([s[:, :i].argmax(1) for i in range(1, s.shape[1] + 1)])


def prefix(prior, obs, m):
    """Features computed from cheap scores and exactly the first m expensive reveals."""
    if obs.shape[1] < m or m >= prior.shape[1] or m < 1:
        raise ValueError(m)
    a = obs[:, :m]
    raw = a[:, :, SCORE] - 0.5 * a[:, :, NULL]
    seen = prior[:, :m] + 1.5 * raw
    i = np.arange(len(prior))
    win = seen.argmax(1)
    best = seen[i, win]
    gap = best - np.partition(seen, -2, axis=1)[:, -2] if m > 1 else np.full(len(i), 40.0)
    features = [
        np.full(len(i), m),
        win,
        prior[:, 0],
        prior[:, m],
        prior[:, 0] - prior[:, m],
        prior[:, 0] - prior[:, 1],
        prior[:, m - 1] - prior[:, m],
        best,
        best - prior[:, m],
        best - prior[:, 0],
        gap,
        raw.max(1),
        raw[i, win],
        raw[:, 0],
        a[i, win, SCORE],
        a[i, win, NULL],
        a[i, win, GAP],
        a[i, win, SIZE],
        a[i, win, LENGTH],
        a[i, win, TRUNC],
        raw.max(1) - raw[:, 0],
        np.logaddexp.reduce(prior[:, m:], axis=1) - best,
    ]
    return np.column_stack(features)


def scores(prior, obs, model=None):
    if model is not None:
        x = np.stack([prefix(prior, obs, i) for i in range(1, prior.shape[1])], 1)
        return model.predict(
            x.reshape(-1, x.shape[2]), prediction_type="RawFormulaVal", thread_count=1
        ).reshape(x.shape[:2])
    s = prior + 1.5 * (obs[:, :, SCORE] - 0.5 * obs[:, :, NULL])
    return np.maximum.accumulate(s, axis=1)[:, :-1] - prior[:, 1:]


def unsafe_max(confidence, winners, allow=None):
    unsafe = winners[:, :-1] != winners[:, -1:]
    if allow is not None:
        unsafe &= allow
    return np.where(unsafe, confidence, -np.inf).max(1)


def threshold(x, alpha):
    if not 0 < alpha < 1:
        raise ValueError(alpha)
    rank = math.ceil((len(x) + 1) * (1 - alpha))
    return np.sort(np.r_[x, np.inf])[rank - 1]


def resolve(confidence, winners, tau):
    n = len(winners)
    stop = np.column_stack([confidence > tau, np.ones(n, bool)]).argmax(1)
    return winners[np.arange(n), stop], stop + 1
