"""A numerical gradient calculation and a bound on the error of each release."""

from dataclasses import dataclass
from operator import index

import numpy as np


@dataclass
class Balance:
    left: np.ndarray
    clock: np.ndarray
    gap: float
    radius: np.ndarray


def balance(chain, steps, initial=None):
    """Project independent odd then even link updates, with squared clock potential."""
    steps = index(steps)
    gain, cost, rebate = [np.asarray(v, dtype=float) for v in chain.data]
    b = rebate[1:]
    if (
        steps < 0
        or gain.ndim != 1
        or cost.shape != gain.shape
        or rebate.shape != gain.shape
        or np.any(gain <= 0)
        or not np.isfinite(gain + cost + rebate).all()
        or np.any(rebate < 0)
    ):
        raise ValueError("Check positive rates, dimensions and steps")
    left = b / 2 if initial is None else np.asarray(initial, dtype=float).copy()
    if left.shape != b.shape or not np.isfinite(left).all() or np.any(left < 0) or np.any(left > b):
        raise ValueError("Invalid starting allocation")

    def read():
        value = cost.copy()
        value[:-1] -= left
        value[1:] -= b - left
        return value / gain

    weight = 1 / (1 / gain[:-1] + 1 / gain[1:])
    for _ in range(steps):
        for parity in (0, 1):
            t = read()
            move = weight * (t[:-1] - t[1:])
            sl = slice(parity, None, 2)
            left[sl] = np.clip(left[sl] + move[sl], 0, b[sl])
    t = read()
    delta = t[:-1] - t[1:]
    err = (b - left) * np.maximum(0, delta) + left * np.maximum(0, -delta)
    gap = float(np.sum(err))
    return Balance(left, t, gap, np.sqrt(2 * gap / gain))
