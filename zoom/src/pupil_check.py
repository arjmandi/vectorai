"""How far a student would have to move to change a forced nonempty view."""

import math

import numpy as np

from .census import solve
from .enumeration import normalize
from .enumeration_addresses import Surface
from .membership import vocabulary
from .pupil_law import Law

CHARGES = (0.20, 0.35, 0.50)
REPORT = (
    "count",
    "price",
    "same",
    "address",
    "uniform",
    "binary",
    "joint",
    "cost",
    "given",
    "shown",
)
SAFETY = 1.0e-7


def term(x, y):
    return x * math.log(x / y) if x else 0.0


def binary(p, t):
    if not 0 <= p <= 1 or not 0 < t < 1:
        raise ValueError("Check boundary")
    return term(p, t) + term(1 - p, 1 - t)


def reverse(p, r):
    if not 0 <= r < p <= 1:
        raise ValueError("Only strict leaders have a positive radius")
    floor = max(p + r - 1.0, 0.0)
    a, b = max(0.0, p - floor), max(0.0, r - floor)
    mid = (a + b) / 2
    return term(a, mid) + term(b, mid)


def radius(values, t, omitted):
    """Three sufficient radii measured as forward KL. No claim for silence."""
    if (
        not 0 < t < 1
        or not 0 <= omitted <= 1
        or values.ndim != 1
        or not len(values)
        or not np.all((values >= 0) & (values <= 1))
    ):
        raise ValueError("Check name probabilities")
    p = np.sort(values)[::-1]
    n = max(1, int((p > t).sum()))
    left = float(p[n - 1])
    right = max(float(omitted), float(p[n]) if n < len(p) else 0.0)
    if not left > right or not right < t or (n > 1 and not left > t):
        return np.zeros(3)
    if n == 1:
        threshold = (left + right) / 2
        if not 0 < threshold < 1:
            return np.zeros(3)
        ordinary = min(binary(right, t), binary(left, threshold), binary(right, threshold))
        combined = min(binary(right, t), reverse(left, right))
        gap = min(t - right, (left - right) / 2)
    else:
        ordinary = min(binary(left, t), binary(right, t))
        combined = ordinary
        gap = min(left - t, t - right)
    return np.maximum(np.array([2 * gap * gap, ordinary, combined]), 0.0)


def forced(panel, surface, c, t):
    p = panel.conditional[:, c]
    # The first member enters before the price starts falling.
    idx = np.flatnonzero(p > t)
    if not len(idx):
        idx = [int(p.argmax())]
    address = surface.convert(panel.spans[idx])
    names = frozenset(map(normalize, surface.decode(address)))
    if len(names) != len(address) or not names:
        raise ArithmeticError("Missing or repeated names")
    return names, frozenset(address)


def assessment(request, teacher, student):
    x, h = teacher
    a = Law.from_scores(x)
    b = Law.from_scores(student)
    d = a.divergence(b)
    prior = a.prior(h)
    tokens = vocabulary(request.words)
    u = solve(x, tokens, 0.20)
    v = solve(student, tokens, 0.20)
    if not (np.allclose(u.logz, a.z) and np.allclose(v.logz, b.z)):
        raise ArithmeticError("Partition mismatch")
    surface = Surface.from_request(request)
    trials = []
    for c in range(1, min(3, len(x)) + 1):
        for t in CHARGES:
            target, pos = forced(u, surface, c, t)
            result, new = forced(v, surface, c, t)
            agree = target == result
            test = d[c] + SAFETY < radius(u.conditional[:, c], t, u.cutoff)
            if np.any(test) and not agree:
                raise ArithmeticError("False certificate")
            trials.append([c, t, agree, pos == new, *test, d[c], len(target), len(result)])
    rows = np.array(trials)
    middle = rows[rows[:, 1] == 0.35]
    score = np.array([max(d), prior @ d, middle[:, 2].mean(), middle[:, 3].mean(), *d[1:]])
    return score, rows
