"""A decision at an intermediate layer can use only its own forecast and the earlier hypothesis."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Exit:
    way: str = "never"
    threshold: float = 0.0
    gap: float = 0.0

    def __post_init__(self):
        if (
            self.way not in ("never", "always", "same", "strong")
            or not np.isfinite(self.threshold)
            or not np.isfinite(self.gap)
        ):
            raise ValueError("Check the exit rule")

    def decide(self, raw, initial):
        r = np.asarray(raw, "d")
        x = np.asarray(initial)
        if (
            r.ndim != 2
            or x.ndim != 2
            or r.shape[1] != 6
            or x.shape != (len(r), 2)
            or not np.isfinite(r).all()
            or not np.isfinite(x).all()
            or np.any(r[:, 1] >= r[:, 2])
            or np.any(x[:, 0] >= x[:, 1])
        ):
            raise ValueError("Invalid prediction")
        if self.way in ("never", "always"):
            return np.full(len(r), self.way == "always", bool)
        accepted = (r[:, 3] - 0.5 * r[:, 4] >= self.threshold) & (r[:, 5] >= self.gap)
        if self.way == "same":
            accepted &= (r[:, 1:3] == x).all(1)
        return accepted


def candidates():
    yield Exit()
    yield Exit("always")
    for way in ("strong", "same"):
        for t in (9, 11, 12, 13, 14):
            for d in (0, 1, 2, 4):
                yield Exit(way, t, d)


def score_head(count):
    # The direct implementation uses a 64-wide projection, two outputs, and one CLS projection.
    # All rows pay the same proxy, including the two extra features.
    n = np.asarray(count, "d")
    return (n * (384 * (64 + 2) + 64 * 2 + 2 * 64) + 384 * 64) / (384**2)


def price(table, layer, before):
    """Cost paired with a Boolean mask. The full prefix and forecast are always paid."""
    if table.shape != (len(before), 12) or layer not in (4, 6, 8) or np.any(table <= 0):
        raise ValueError("Check layer prices")
    return table[:, :layer].sum(1) + score_head(before), table[:, layer:].sum(1)


def join(early, accepted, late):
    """Restore paid continuation rows in order. Never require a late forecast for an exited row."""
    mask = np.asarray(accepted)
    if (
        mask.dtype != bool
        or mask.shape != (len(early),)
        or early.shape != (len(mask), 6)
        or late.shape != (np.count_nonzero(~mask), 6)
        or not np.isfinite(early[mask]).all()
        or not np.isfinite(late).all()
    ):
        raise ValueError("Missing or invalid exit or continuation")
    y = early.copy()
    y[~mask] = late
    return y
