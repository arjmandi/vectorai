"""Accumulate squared errors before taking ratios or resampling entire questions."""

import numpy as np
from scipy.special import expit

from .tangent import Signal, features


def combined(a, b):
    weight = expit(a.z - b.z)
    c = weight[:, None]
    y = c * a.y + (1 - c) * b.y
    change = (weight * (1 - weight) * (a.slope - b.slope))[:, None]
    d = c * a.d + (1 - c) * b.d + change * (a.y - b.y)
    return Signal(y, np.logaddexp(a.z, b.z), d, weight * a.slope + (1 - weight) * b.slope)


def predict_many(q, models):
    """Reuse identical key features only for offline grading."""
    by_keys = {}
    result = {}
    for name, m in models.items():
        key = (m.k.shape, m.k.tobytes(), m.b.tobytes())
        by_keys.setdefault(key, []).append(name)
    for group in by_keys.values():
        p, w, z, slope = features(q, models[group[0]])
        seen = {}
        for name in group:
            data = models[name].v.astype(float, copy=False)
            key = data.tobytes()
            if key not in seen:
                seen[key] = Signal(p @ data, z, w @ data, slope)
            result[name] = seen[key]
    return {k: result[k] for k in models}


def norm2(a):
    if a.ndim == 2:
        return np.einsum("ij,ij->i", a, a)
    if a.ndim == 1:
        return a * a
    raise ValueError("Expected a sequence of vectors or scalars")


def contributions(goal, guess):
    return np.column_stack(
        (
            norm2(goal.y),
            norm2(guess.y - goal.y),
            norm2(goal.d),
            norm2(guess.d - goal.d),
            norm2(guess.z - goal.z),
            norm2(guess.slope - goal.slope),
            np.ones(len(goal.z)),
        )
    )


def difference(x, y):
    return Signal(*(a - b for a, b in zip(x.as_tuple(), y.as_tuple(), strict=True)))


def parts(truth, est):
    a, b = truth
    x, y = est
    aa = contributions(a, x)
    bb = contributions(b, y)
    pair = contributions(difference(a, b), difference(x, y))
    both = contributions(combined(a, b), combined(x, y))
    return np.stack((aa, bb, pair, both), axis=1)


def total(x):
    a, b, c, d, e, f, n = np.moveaxis(x, -1, 0)
    if np.any(n <= 0):
        raise ValueError("Zero observations")
    return dict(
        relative=np.sqrt(b / np.maximum(a, 1.0e-30)),
        velocity=np.sqrt(d / np.maximum(c, 1.0e-30)),
        rmse_z=np.sqrt(e / n),
        rmse_slope=np.sqrt(f / n),
        response_energy=a,
        square_error=b,
        derivative_energy=c,
        derivative_error=d,
        count=n,
    )


def draws(n, rep=10_000, seed=5261):
    if n <= 0 or rep <= 0:
        raise ValueError("Nonempty panel and resampling count required")
    req = np.random.default_rng(seed).integers(n, size=(rep, n))
    ix = req + n * np.arange(rep)[:, None]
    return np.bincount(ix.ravel(), minlength=n * rep).reshape(rep, n)


def paired(a, b, resamples, comparisons=4):
    if (
        a.shape != b.shape
        or a.ndim != 2
        or len(a) != resamples.shape[1]
        or comparisons < 1
        or a.shape[1] != 7
        or not np.array_equal(a[:, [0, 2, 6]], b[:, [0, 2, 6]])
    ):
        raise ValueError("Incompatible comparisons")
    x, y = total(a.sum(axis=0))["relative"], total(b.sum(axis=0))["relative"]
    delta = total(resamples @ a)["relative"] - total(resamples @ b)["relative"]
    tail = 0.025 / comparisons
    lo, hi, adjlo, adjhi = np.quantile(delta, [0.025, 0.975, tail, 1 - tail])
    return dict(
        field=x,
        direct=y,
        delta=x - y,
        lo=lo,
        hi=hi,
        lower=adjlo,
        upper=adjhi,
        questions=len(a),
        draws=len(resamples),
        correction=comparisons,
    )


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.0e-8)


def ranking(doc, request, centered=False):
    if centered:
        base = doc.mean(axis=0)
        doc = doc - base
        request = request - base
    score = unit(request) @ unit(doc).T
    return np.argsort(-score, axis=1, kind="stable")


def retrieval(order, full, gold):
    if order.shape != full.shape or len(order) != len(gold):
        raise ValueError("Mismatched panels")
    ranks = np.array(
        [
            next((i + 1 for i, t in enumerate(row) if t in ids), np.inf)
            for row, ids in zip(order, gold, strict=True)
        ]
    )
    agree = np.all(np.sort(order[:, :3]) == np.sort(full[:, :3]), axis=1)
    return dict(
        n=len(gold),
        agree=int(agree.sum()),
        hit1=int((ranks <= 1).sum()),
        hit3=int((ranks <= 3).sum()),
        hit10=int((ranks <= 10).sum()),
        mrr=float(np.mean(1 / ranks)),
    )
