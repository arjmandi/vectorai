"""Causal second-order measurements of a sequence of nested readings."""

import numpy as np

from .guten import check
from .lavender import histories

BLENDS = ("raw", "bounded")
FORMS = ("current", "history", "products", "symmetric", "matrix", "latest", "area")
DIM = 23
WHOLE = 4 * DIM
TRI = np.triu_indices(DIM, 1)
SIZE = dict(
    current=DIM,
    history=WHOLE,
    products=WHOLE + DIM * (DIM + 1) // 2,
    symmetric=WHOLE + len(TRI[0]),
    matrix=WHOLE + DIM**2,
    latest=WHOLE + DIM**2,
    area=WHOLE + len(TRI[0]),
)


def verify(values, words):
    n = len(values)
    check(words.shape == (n, 4) and values.shape == (n, 4, 11, 3) and np.isfinite(values).all())
    check((words[:, 0] == 0).all() and (np.diff(words.astype(int), axis=1) >= 0).all())
    check((words <= [0, 48, 112, 224]).all())
    check(not np.diff(values, axis=1)[np.diff(words, axis=1) == 0].any())


def contrasts(scores):
    return (scores[:, :, :, :2].astype(float) - scores[:, :, :, 2, None]).reshape(
        len(scores), 4, DIM - 1
    )


def factor(scores):
    x = contrasts(scores)
    return np.maximum(1.0e-6, np.sqrt((x * x).mean((0, 1))))


def observe(scores, words, scale, blend):
    verify(scores, words)
    check(blend in BLENDS and scale.shape == (DIM - 1,) and (scale > 0).all())
    x = contrasts(scores) / scale
    if blend == "bounded":
        x = np.tanh(x)
    return np.concatenate([x, words[:, :, None] / 224.0], axis=2)


def memories(x, words):
    """Question, first, previous and current are sufficient for three reading steps."""
    check(x.shape == (*words.shape, DIM))
    return histories(x[:, :, None, :], words)


def sequence(x, words, form):
    """Only materialize as many columns as requested for this block."""
    check(form in FORMS and x.shape == (*words.shape, DIM) and words.shape[1] == 4)
    if form == "current":
        return x
    h = memories(x, words).reshape(*words.shape, WHOLE)
    if form == "history":
        return h
    if form == "products":
        i, j = np.triu_indices(DIM)
        extra = x[:, :, i] * x[:, :, j]
    else:
        z = np.zeros((len(x), DIM, DIM))
        add = []
        for k in range(4):
            if k:
                active = words[:, k] > words[:, k - 1]
                next_pair = x[active, k - 1, :, None] * x[active, k, None, :]
                if form == "latest":
                    z[active] = next_pair
                else:
                    z[active] += next_pair
            if form in ("area", "symmetric"):
                a, b = TRI
                add.append(z[:, a, b] + (-1 if form == "area" else 1) * z[:, b, a])
            else:
                add.append(z.reshape(len(x), -1).copy())
        extra = np.stack(add, axis=1)
    result = np.concatenate([h, extra], axis=-1)
    check(result.shape == (*words.shape, SIZE[form]) and np.isfinite(result).all())
    return result


def quadratic_area(h):
    """Fixed quadratic readout for any history with at most three distinct updates."""
    u = h[:, :, [1, 2, 3, 0]]
    i, j = TRI
    x = u[:, :, :, i]
    y = u[:, :, :, j]
    return (x[:, :, :-1] * y[:, :, 1:] - y[:, :, :-1] * x[:, :, 1:]).sum(axis=2)


def direct(x):
    """Integrate X_i dX_j - X_j dX_i on the line segments, using their midpoints."""
    i, j = TRI
    dx = np.diff(x, axis=1, prepend=np.zeros_like(x[:, :1]))
    a = x - 0.5 * dx
    return (a[:, :, i] * dx[:, :, j] - a[:, :, j] * dx[:, :, i]).cumsum(1)


def untrained(scores):
    check(scores.shape[1:] == (4, 11, 3))
    return np.concatenate(
        (
            scores,
            scores[:, :, :6].mean(2, keepdims=True),
            scores[:, :, 6:].mean(2, keepdims=True),
            scores.mean(2, keepdims=True),
        ),
        2,
    )
