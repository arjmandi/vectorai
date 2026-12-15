"""Conditional probability of a phrase and the sentence to which it belongs."""

import numpy as np

from .native import extension

SIZE, LOG, PEAK, START, END, FIRST, LAST, MASS_A, MASS_B, POINT_A, POINT_B = range(11)


def evaluate(scores, lines, count, width=30, temperature=1.0, brute=False):
    return extension("fact_spans").read(scores, lines, count, width, temperature, brute)


def channels(values):
    """Compare constrained and unconstrained pair scores at the same temperature."""
    start = values[:, FIRST]
    end = values[:, LAST]
    return dict(
        joint=values[:, LOG],
        peak=values[:, PEAK],
        free=values[:, MASS_A] + values[:, MASS_B],
        starts=start,
        ends=end,
        peaks=start + end,
        start_mass=values[:, MASS_A],
        end_mass=values[:, MASS_B],
    )


def weights(x):
    high = x.max(initial=-np.inf)
    if not np.isfinite(high):
        return np.zeros(len(x))
    a = np.exp(x - high)
    return a / a.sum()


def decision(values, key="joint"):
    logits = channels(values)[key]
    if not np.any(np.isfinite(logits)):
        return None
    line = int(logits.argmax())
    return line, int(values[line, START]), int(values[line, END])


def fields(values):
    """Sentence-by-feature array. Empty/truncated sentences get no mass."""
    parts = []
    inside = values[:, SIZE] > 0
    for v in channels(values).values():
        prob = weights(v)
        margin = np.full(len(v), -40.0)
        if inside.any():
            margin[inside] = np.maximum(v[inside] - v[inside].max(), -40.0)
        parts.extend(
            (
                np.where(inside, v, -80.0),
                margin,
                prob,
                np.broadcast_to(prob.max(initial=0.0), v.shape),
            )
        )
    z = values[inside]
    extras = np.zeros((len(values), 6))
    extras[inside] = np.column_stack(
        [
            z[:, LOG] - z[:, PEAK],
            z[:, MASS_A] + z[:, MASS_B] - z[:, LOG],
            z[:, END] - z[:, START] + 1,
            z[:, POINT_B] - z[:, POINT_A] + 1,
            z[:, POINT_B] >= z[:, POINT_A],
            z[:, SIZE],
        ]
    )
    return np.column_stack((*parts, extras)).astype("f")
