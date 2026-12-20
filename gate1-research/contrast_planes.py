"""Adaptive bisectors and median planes of conditional public responses."""

from itertools import combinations

import numpy as np


def split(x):
    """Choose one balanced hyperplane with the largest empirical half gap."""
    x = np.asarray(x, dtype="f8")
    n = len(x)
    if n not in (2, 4, 8) or x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Invalid response bank")
    # Use a pair direction. No free hyperplane or decoded branch index.
    i, j = np.array(list(combinations(range(n), 2))).T
    directions = x[j] - x[i]
    norm = np.linalg.norm(directions, axis=1)
    if np.min(norm) < 1e-6:
        raise ValueError("Indistinguishable candidates")
    unit = directions / norm[:, None]
    values = unit @ x.T
    gap = np.sort(values, axis=1)[:, n // 2 - 1 : n // 2 + 1]
    margins = gap[:, 1] - gap[:, 0]
    best = int(np.argmax(margins))
    if margins[best] < 1.0e-7:
        raise ValueError("No balanced separation")
    h = float(margins[best] / 2)
    cut = float(gap[best].mean())
    return unit[best], cut, h, values[best] >= cut


def compare(bank, *, state=None, answers=None):
    """Serialize continuous inequalities or restore them from paid signs."""
    if (state is None) == (answers is None):
        raise ValueError("Use a state or observed signs")
    bank = np.asarray(bank, dtype="f8")
    n = len(bank)
    if n not in (2, 4, 8):
        raise ValueError("Unsupported number of candidates")
    k = n.bit_length() - 1
    if state is not None:
        if state.shape != bank.shape[1:] or not np.isfinite(state).all():
            raise ValueError("Invalid row")
    elif len(answers) != k or not np.isin(answers, [0, 1]).all():
        raise ValueError("Missing or surplus signs")
    selected = np.arange(n)
    rows = []
    code = []
    for j in range(k):
        normal, cut, h, side = split(bank[selected])
        bit = int(normal @ state >= cut) if state is not None else int(answers[j])
        code.append(bit)
        rows.append((normal, cut, h))
        selected = selected[side == bit]
    if len(selected) != 1:
        raise ValueError("Incomplete partition")
    return code, int(selected[0]), rows
