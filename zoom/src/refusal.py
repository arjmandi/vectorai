"""A refusal action competes with evidence. Read nothing if every answer loses to it."""

import math
from dataclasses import dataclass

import numpy as np

from .flow import penalty


def threshold(negative_scores, alpha):
    scores = np.asarray(negative_scores, "d")
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all() or not 0 < alpha < 1:
        raise ValueError("Supply finite negative calibration scores and an error probability")
    rank = math.ceil((len(scores) + 1) * (1.0 - alpha))
    if rank > len(scores):
        return float("inf")
    return float(np.partition(scores, rank - 1)[rank - 1])


@dataclass(frozen=True)
class Selective:
    weight: float
    cap: float
    slope: float
    center: float
    null: float

    def __post_init__(self):
        if not (
            np.isfinite([self.weight, self.cap, self.slope, self.center, self.null]).all()
            and self.weight >= 0
            and self.slope > 0
        ):
            raise ValueError("Invalid evidence rule")

    def ceiling(self, prior):
        return self.weight * np.minimum(np.asarray(prior, "d"), self.cap)

    def cost(self, obs):
        return penalty(obs, self.slope, self.center, self.null)

    def scores(self, b, obs):
        return self.ceiling(b) + self.cost(obs)

    def read(self, prior, observe, floor):
        upper = self.ceiling(prior)
        if (
            upper.ndim != 1
            or not len(upper)
            or not np.isfinite(upper).all()
            or np.any(upper[1:] > upper[:-1])
            or np.isnan(floor)
        ):
            raise ValueError("Expected finite descending bounds and a threshold")
        index = -1
        best = float(floor)
        used = 0
        for i, u in enumerate(upper):
            if u <= best:
                break
            loss = float(self.cost(observe(i)))
            if np.isnan(loss) or loss > 0:
                raise ValueError("Invalid verifier signal")
            used += 1
            if u + loss > best:
                best = u + loss
                index = i
        return index, used

    def replay(self, b, obs, floor):
        upper = self.ceiling(b)
        s = upper + self.cost(obs)
        if (
            s.ndim != 2
            or not s.shape[1]
            or not np.isfinite(s).all()
            or (np.diff(upper, axis=1) > 0).any()
            or np.isnan(floor)
        ):
            raise ValueError("Expected a finite ordered problem")
        best = np.maximum.accumulate(s, axis=1)
        previous = np.maximum(floor, np.column_stack([np.full(len(s), -np.inf), best[:, :-1]]))
        work = (upper > previous).sum(1)
        chosen = np.where(best[:, -1] > floor, s.argmax(1), -1)
        if (chosen >= work).any():
            raise AssertionError("A selected address was never inspected")
        return chosen, work
