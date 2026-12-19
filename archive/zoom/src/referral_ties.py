"""Eliminate request-index tie breaking, and bound the advantage of knowing the answer key."""

import json
from hashlib import sha256

import numpy as np

from .referral_bound import counts
from .referral_grade import probabilities


def digest_order(inputs):
    keys = [
        sha256(
            json.dumps([r.x.question, r.x.words], ensure_ascii=False, separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest()
        for r in inputs
    ]
    if len(set(keys)) != len(inputs):
        raise ValueError("Text duplicate, need a tied-group rule")
    return np.argsort(keys).argsort()


def tie_masks(values, k):
    n = len(values)
    if values.ndim != 1 or not 0 <= k <= n or not n or not np.isfinite(values).all():
        raise ValueError("Unusable priorities")
    z = np.partition(values, n - k)[n - k] if k else np.inf
    required, boundary = values > z, values == z
    quota = k - int(required.sum())
    if not 0 <= quota <= boundary.sum():
        raise ArithmeticError("Wrong boundary mass")
    return required, boundary, quota


def allocations(values, k, key):
    n = len(values)
    if key.shape != (n,) or not np.array_equal(np.sort(key), np.arange(n)):
        raise ValueError("A total order over requests is required")
    fixed, tied, quota = tie_masks(values, k)
    original = probabilities(n, np.argsort(-values, kind="stable"), k)
    hashed = probabilities(n, np.lexsort((key, -values)), k)
    uniform = fixed.astype(float)
    if quota:
        uniform[tied] = quota / tied.sum()
    return dict(index=original, digest=hashed, expected=uniform)


def extremes(a, b, values, k):
    """Min and max exact micro F1 after paying for exactly k requests, respecting strict ranks."""
    a, b = counts(a), counts(b)
    if (
        len(a) != len(values)
        or a.shape != b.shape
        or not np.array_equal(a[:, 2], b[:, 2])
        or (int(a.sum()) + int(b.sum())) ** 2 > np.iinfo(np.int64).max // 4
    ):
        raise ValueError("Incompatible figures")
    fixed, tied, quota = tie_masks(values, k)
    x = np.where(fixed[:, None], b, a)
    u, v = x[:, 0].sum(), x[:, 1:].sum()
    delta = (b - a)[tied, :2]
    choices = []
    for sign in (-1, 1):
        h, d = u, v
        # The fixed-only solution need not be feasible. Start at the first valid subset.
        pick = np.arange(quota)
        while True:
            h, d = u + delta[pick, 0].sum(), v + delta[pick, 1].sum()
            g = sign * (d * delta[:, 0] - h * delta[:, 1])
            pick = np.argsort(-g, kind="stable")[:quota]
            trial_h, trial_d = u + delta[pick, 0].sum(), v + delta[pick, 1].sum()
            increment = sign * (trial_h * d - h * trial_d)
            if increment < 0:
                raise ArithmeticError("Lost incumbent")
            if increment == 0:
                break
        choices.append(2 * h / d)
    return dict(strict=fixed.sum(), tied=tied.sum(), quota=quota, low=choices[0], high=choices[1])


def gains(a, b, h, d):
    a, b = counts(a), counts(b)
    if (
        a.shape != b.shape
        or not np.array_equal(a[:, 2], b[:, 2])
        or d <= 0
        or h < 0
        or 2 * h > d
        or max(h, d) > np.iinfo(np.int64).max // 2_000_001
    ):
        raise ValueError("Bad surplus comparison")
    delta = b - a
    return d * delta[:, 0] - h * delta[:, 1]


def diagnosis(a, b, g, weights, ids, reference):
    """Decompose regret at an unconstrained optimum into missed gains and harmful purchases."""
    u, v, w = a[ids], b[ids], weights[ids]
    h, d = reference
    choice = u + w[:, None] * (v - u)
    x, y = choice[:, 0].sum(), choice[:, 1:3].sum()
    val = g[ids]
    pos = np.maximum(val, 0)
    neg = np.maximum(-val, 0)
    return dict(
        n=len(u),
        paid=w.sum(),
        positive=np.sum(val > 0),
        selected_good=w @ (val > 0),
        selected_bad=w @ (val < 0),
        selected_neutral=w @ (val == 0),
        missed=(1 - w) @ pos,
        spent=w @ neg,
        all_gain=pos.sum(),
        gain=w @ pos,
        total_d=y,
        score=2 * x / y,
        gap=2 * h / d - 2 * x / y,
    )
