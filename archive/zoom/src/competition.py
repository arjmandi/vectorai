"""Choose a cached source span or open a full reader, with a single exact stopping rule."""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp


@dataclass(frozen=True)
class Competition:
    gain: float
    reliability: float
    reward: float
    scale: float
    center: float
    null: float
    cap: float
    slope: float

    def __post_init__(self):
        if (
            min(self.gain, self.reliability, self.reward, self.scale, self.cap, self.slope) < 0
            or not np.isfinite(list(vars(self).values())).all()
            or self.scale == 0
            or self.slope == 0
        ):
            raise ValueError("Invalid competition coefficients")

    def proposals(self, prior, evidence, pair):
        """One known score and one upper bound per paragraph, before an expensive call."""
        if (
            prior.ndim != 2
            or not prior.size
            or prior.shape != evidence.shape
            or pair.shape != prior.shape
            or not all(np.isfinite(v).all() for v in (prior, evidence, pair))
        ):
            raise ValueError("One finite score of each kind per address")
        b = prior.astype("d") + self.gain * evidence
        q = pair + self.reliability * (b - logsumexp(b, axis=1, keepdims=True))
        return b, b + self.slope * (q + self.reward)

    def loss(self, score, null):
        x = (np.asarray(score, "d") - self.null * np.asarray(null, "d") - self.center) * self.scale
        if not np.isfinite(x).all():
            raise ValueError("Expected finite scores")
        return np.maximum(-self.cap, -np.logaddexp(0.0, -x))


def replay(upper, known, loss):
    """Simulate an exact sorted search. Return original address, cheap flag and visits."""
    if (
        upper.ndim != 2
        or not upper.size
        or upper.shape != known.shape
        or loss.shape != known.shape
        or not all(np.isfinite(v).all() for v in (upper, known, loss))
        or np.any(loss > 0)
    ):
        raise ValueError("Expected aligned finite scores with an upper bound")
    order = np.argsort(-upper, axis=1, kind="stable")
    u = np.take_along_axis(upper, order, axis=1)
    real = np.take_along_axis(upper + loss, order, axis=1)
    n = len(upper)
    first = known.argmax(1)
    row = np.arange(n)
    actions = np.column_stack([known[row, first], real])
    visits = (np.maximum.accumulate(actions, axis=1)[:, :-1] < u).sum(1)
    which = actions.argmax(1)
    assert np.all(which <= visits)
    cheap = which == 0
    return np.where(cheap, first, order[row, which - 1]), cheap, visits


def lazy(upper, known, observe):
    """Single-query implementation. The callback returns a nonpositive correction."""
    u = np.asarray(upper, "d")
    a = np.asarray(known, "d")
    if (
        u.ndim != 1
        or u.shape != a.shape
        or not len(a)
        or not np.isfinite(a).all()
        or not np.isfinite(u).all()
    ):
        raise ValueError("A finite score and bound are required for every address")
    winner = int(a.argmax())
    value = a[winner]
    cheap = True
    count = 0
    for j in np.argsort(-u, kind="stable"):
        if u[j] <= value:
            break
        diff = observe(int(j))
        count += 1
        if not np.isfinite(diff) or diff > 0:
            raise ValueError("A correction exceeded its upper bound")
        if u[j] + diff > value:
            value = u[j] + diff
            winner = int(j)
            cheap = False
    return winner, cheap, count
