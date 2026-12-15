"""When is it safe to skip inspecting a title pair, reversing its order, or running search?"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Policy:
    cap: float
    slope: float
    target: float
    outside: float
    directions: int = 2

    def __post_init__(self):
        if not (
            np.isfinite([self.cap, self.slope, self.target, self.outside]).all()
            and self.cap >= 0
            and self.slope >= 0
            and self.directions in (1, 2)
        ):
            raise ValueError("Invalid pair inspection parameters")

    def adjust(self, v):
        return np.clip(self.slope * (np.asarray(v, dtype="d") - self.target), -self.cap, 0.0)


@dataclass
class Result:
    choice: np.ndarray
    opened: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    margin: np.ndarray


def validate(base, width):
    x = np.asarray(base, dtype="d")
    n = np.asarray(width)
    if (
        x.ndim != 2
        or not x.size
        or n.shape != (len(x),)
        or not np.issubdtype(n.dtype, np.integer)
        or (n < 1).any()
        or (n > x.shape[1]).any()
        or not np.isfinite(x).all()
    ):
        raise ValueError("Missing or invalid candidate scores")
    idx = np.arange(x.shape[1])[None, :]
    return np.where(idx < n[:, None], x, -np.inf)


def full(base, width, evidence, policy):
    x = validate(base, width)
    obs = np.asarray(evidence, dtype="d")
    if obs.shape != x.shape + (2,):
        raise ValueError("Both directed inputs are required")
    score = obs[:, :, : policy.directions].max(2)
    if not np.isfinite(score[np.isfinite(x)]).all():
        raise ValueError("Missing directed score")
    z = x + policy.adjust(np.where(np.isfinite(x), score, 0.0))
    return np.column_stack([z, np.full(len(x), policy.outside)]).argmax(1)


def inspect(base, width, measure, policy):
    """Call measure(rows, proposals, orientations) only on unresolved coordinates.

    The last index is the outside action. Earlier positions win ties, even for an
    unfinished leader. Inspection order is deterministic for fixed observations.
    """
    x = validate(base, width)
    m, k = x.shape
    outside = np.full(m, policy.outside)
    hi = np.column_stack([x, outside])
    lo = np.column_stack([x - policy.cap, outside])
    opened = np.zeros((m, k, 2), dtype=bool)
    ids = np.arange(m)
    margin = np.zeros(m)
    for _ in range(k * policy.directions + 1):
        leader = lo[ids].argmax(1)
        high = hi[ids].copy()
        high[np.arange(len(ids)), leader] = -np.inf
        rival = high.argmax(1)
        gap = lo[ids, leader] - hi[ids, rival]
        margin[ids] = gap
        uncertain = (gap < 0) | ((gap == 0) & (leader > rival))
        ids = ids[uncertain]
        if not len(ids):
            return Result(lo.argmax(1), opened, lo, hi, margin)
        priority = np.where(lo[ids, :k] < hi[ids, :k], hi[ids, :k], -np.inf)
        j = priority.argmax(1)
        if not np.isfinite(priority.max(1)).all():
            raise ArithmeticError("No unresolved coordinate can affect the decision")
        direction = opened[ids, j, 0].astype(int)
        if (direction >= policy.directions).any():
            raise ArithmeticError("Repeat verification")
        obs = np.asarray(measure(ids.copy(), j, direction), dtype="d")
        if obs.shape != (len(ids),) or not np.isfinite(obs).all():
            raise ValueError("Missing verification results")
        opened[ids, j, direction] = True
        lo[ids, j] = np.maximum(lo[ids, j], x[ids, j] + policy.adjust(obs))
        last = direction == policy.directions - 1
        hi[ids[last], j[last]] = lo[ids[last], j[last]]
    raise ArithmeticError("Input count exceeded the finite candidate list")
