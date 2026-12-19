"""Evaluation of the predicted context fields without any trainable components."""

import numpy as np

from .maple_data import NAMES
from .rowan import METHODS, check, retain

LEARNED = ("answer", "attention", "effect", "plus_attention", "plus_effect")
ALL = (*LEARNED, *("teacher_" + k for k in METHODS))


def fill(pack, y):
    check(
        y.shape == (len(pack.ids), int(pack.length.max()), len(NAMES))
        and (y >= 0).all()
        and np.isfinite(y).all()
        and np.max(np.abs(y.sum(1) - 1)) < 0.0002
    )
    result = np.zeros((*pack.ids.shape, len(NAMES)), float)
    i, j = np.nonzero(pack.doc)
    result[i, j] = y[i, j - pack.begin[i]]
    check(np.max(np.abs(result.sum(1) - 1)) < 0.0002)
    return result


def offer(x):
    answer = x[:, :, :2].mean(2)
    effect = x[:, :, 2]
    attention = x[:, :, 4]
    return dict(
        answer=answer,
        attention=attention,
        effect=effect,
        plus_attention=0.55 * answer + 0.45 * attention,
        plus_effect=0.55 * answer + 0.45 * effect,
    )


def difference(actual, guess, doc):
    check(actual.shape == guess.shape == (*doc.shape, 5))
    a = actual * np.log(np.maximum(1.0e-20, actual) / np.maximum(1.0e-20, guess))
    b = 0.5 * np.abs(actual - guess)
    stats = []
    for j in range(len(NAMES)):
        p = actual[:, :, j]
        q = guess[:, :, j]
        keep = retain(q, doc, 0.50)
        goal = retain(p, doc, 0.50)
        uniform = keep.sum(1) / doc.sum(1)
        stats.append(
            dict(
                divergence=a[:, :, j].sum(1),
                tv=b[:, :, j].sum(1),
                recovered=(p * keep).sum(1),
                best=(p * goal).sum(1),
                random=uniform,
            )
        )
    return stats


def thresholds(mask, pack, correct, chosen):
    same = (chosen[:, 1:3] == correct[:, 1:3]).all(1)
    present = pack.surviving(mask, correct)
    check(not (same & ~present).any())
    return dict(
        same=same,
        possible=present,
        lost=~present,
        context=present & ~same,
        tokens=mask.sum(1),
        original=pack.length,
    )
