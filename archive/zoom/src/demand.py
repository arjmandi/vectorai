"""Online and uniform-without-replacement demand for persistent document vectors."""

from math import comb

import numpy as np


def coverage(touches, fees, labels=(1, 2, 4, 8, 16, 32, 64)):
    touches = np.asarray(touches)
    fees = np.asarray(fees)
    if (
        touches.ndim != 2
        or touches.dtype != bool
        or min(touches.shape) <= 0
        or fees.shape != (touches.shape[1],)
        or fees.dtype.kind not in "iu"
        or fees.min() < 1
        or fees.max() > (1 << 60) // len(fees)
    ):
        raise ValueError("Invalid request mask or document price")
    n, size = touches.shape
    freq = touches.sum(0)
    hist = np.bincount(freq, fees, minlength=n + 1)
    first = np.where(freq > 0, np.argmax(touches, axis=0), n)
    total = int(fees.sum())
    cumulative = np.cumsum(np.sum(touches * fees, axis=1))
    for label in (*labels, "all"):
        m = n if label == "all" else label
        if not isinstance(m, int) or m <= 0:
            raise ValueError("Positive prefix required")
        if m > n:
            continue
        den = comb(n, m)
        prob = np.array([(den - comb(n - b, m)) / den for b in range(n + 1)])
        built = first < m
        fee = int(fees[built].sum())
        yield dict(
            at=str(label),
            requests=m,
            paragraphs=size,
            built=int(built.sum()),
            total=total,
            paid=fee,
            fraction=fee / total,
            expected=float(hist @ prob) / total,
            scores=int(cumulative[m - 1]),
            repeated=int(cumulative[m - 1]) - fee,
        )
