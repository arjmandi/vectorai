"""An exact first answer followed by an explicit, cheaper reading list."""

import numpy as np

from .flow import penalty, replay
from .read import GAP, NULL, SCORE, SIZE


def mask(shape, lengths):
    a = np.asarray(lengths)
    if (
        a.shape != (shape[0],)
        or not np.issubdtype(a.dtype, np.integer)
        or (a < 1).any()
        or (a > shape[1]).any()
    ):
        raise ValueError("An exact answer requires at least one observation")
    return np.arange(shape[1])[None, :] < a[:, None]


def score(x, settings):
    p = penalty(x, settings["scale"], settings["center"], settings["null"])
    return np.maximum(-settings["limit"], p)


def complete(b, x, settings):
    y = score(x, settings)
    pos, depth = replay(b, y)
    return pos, depth, y


def top(b, w):
    b = b.copy()
    b[np.arange(len(b)), w] = np.inf
    return np.argsort(-b, axis=1, kind="stable")


def signals(b, obs, depth, settings):
    """Only prefix payloads are passed through to the decision."""
    known = mask(b.shape, depth)
    a = np.where(known[:, :, None], obs, 0)
    if not (np.isfinite(b).all() and np.isfinite(a).all() and (np.diff(b, axis=1) <= 0).all()):
        raise ValueError("Check prior and observed prefix")
    delta = score(a, settings)
    value = np.where(known, b + delta, -np.inf)
    best = np.argmax(value, axis=1)
    if (np.max(np.where(known, -np.inf, b), axis=1) > np.max(value, axis=1)).any():
        raise ValueError("The first answer has not been certified")
    return known, a, delta, value, best


def reading(b, obs, depth, settings, strength=1.0, fallback=-4.0):
    if not (0 <= strength <= 2 and -settings["limit"] <= fallback <= 0):
        raise ValueError("Invalid tail rule")
    known, _, delta, _, w = signals(b, obs, depth, settings)
    return top(b + strength * np.where(known, delta, fallback), w)


def descriptors(b, obs, depth, settings):
    known, a, delta, value, best = signals(b, obs, depth, settings)
    ix = np.arange(len(b))
    maxp = value.max(1, keepdims=True)
    y = b + np.where(known, delta, 0.0)
    spread = b - b.mean(1, keepdims=True)
    rows = [
        b,
        spread,
        b - b[:, :1],
        b - maxp,
        b - b[:, -1:],
        np.arange(b.shape[1])[None, :],
        known,
        np.asarray(depth)[:, None],
        np.where(known, delta, 0),
        y - maxp,
        maxp,
        np.where(known, y - b[:, :1], 0),
        b[:, 0:1] - b[:, 1:2],
    ]
    for j in (SCORE, NULL, GAP, SIZE):
        rows.extend([a[:, :, j], a[ix, best, j][:, None]])
    rows.append(a[:, :, SCORE] - 0.5 * a[:, :, NULL])
    return best, np.stack(np.broadcast_arrays(*rows), -1).astype("f")


def predict(b, obs, depth, settings, model):
    best, x = descriptors(b, obs, depth, settings)
    z = model.predict(x.reshape(-1, x.shape[-1]), prediction_type="RawFormulaVal", thread_count=1)
    return top(z.reshape(b.shape), best)
