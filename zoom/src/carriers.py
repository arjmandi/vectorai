"""Deterministic interventions on a calibration stream. No question or target volume is used."""

import numpy as np


def blocks(stream, types, rng):
    if (
        stream.ndim != 1
        or stream.dtype.kind not in "ui"
        or len(stream) < 64
        or not 1 <= types <= 65536
        or stream.max() >= types
        or stream.min() < 0
    ):
        raise ValueError("Check calibration codes")
    permutation = rng.permutation(types)
    n = (types + 7) // 8
    starts = rng.integers(len(stream) - 63, size=n)
    positions = starts[:, None] + np.arange(64)
    context = stream[positions].astype(np.int64)
    chosen = rng.integers(8, size=(n, 8)) + 8 * np.arange(8)
    rows = np.arange(types) // 8
    cols = chosen.reshape(-1)[:types]
    context[rows, cols] = permutation
    return context, rows, cols, permutation


def sample(stream, types, passes=8, seed=41710):
    if passes < 1:
        raise ValueError("Need at least one context")
    rng = np.random.default_rng(seed)
    for _ in range(passes):
        yield blocks(stream, types, rng)
