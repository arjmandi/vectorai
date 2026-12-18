"""Exact top two nested paths among arbitrary offered sets of physical words."""

from dataclasses import dataclass

import numpy as np

from .acacia_features import overlap
from .acacia_flow import Q
from .guten import WIDTHS, check

PLACEMENTS = ("independent", "forward", "coupled")


def pair(score, valid):
    """First and second largest scores per row, retaining original index order in a tie."""
    check(score.ndim == 1 and valid.ndim == 2 and valid.shape[1] == len(score))
    z = np.where(valid, score[None, :], -1)
    first = z.argmax(1)
    ix = np.arange(len(first))
    winner = z[ix, first].copy()
    z[ix, first] = -1
    return first, winner, z.max(1)


@dataclass(frozen=True)
class Market:
    allow: np.ndarray
    smaller: np.ndarray
    middle: np.ndarray
    lower: np.ndarray
    higher: np.ndarray

    @classmethod
    def make(cls, views):
        check(tuple(sorted(set(views))) == views)
        w = np.asarray([sum(b - a for a, b in v) for v in views], "i")
        check(w.min() <= 48 and w.max() <= 224)
        allow = w[None, :] <= np.array(WIDTHS)[:, None]
        contained = overlap(views, w) == w[:, None]
        # Every affordable middle choice with at least one short subset has a continuation.
        m = np.flatnonzero(allow[1] & (allow[0] @ contained))
        check(len(m) > 0)
        low = contained[:, m].T & allow[0]
        upper = contained[m] & allow[2]
        check(low.any(1).all() and upper.any(1).all())
        return cls(allow, contained, m, low, upper)

    def choose(self, score):
        check(
            score.dtype == np.dtype("i8")
            and score.shape == (self.allow.shape[1],)
            and score.min() >= 0
            and score.max() <= Q
        )
        a, b, c = pair(score, self.allow)
        margin = np.where(c >= 0, b - c, -1)
        forward = a.copy()
        for j in (1, 2):
            valid = self.allow[j] & self.smaller[forward[j - 1]]
            check(valid.any())
            forward[j] = int(np.where(valid, score, -1).argmax())
        left, x, runner_x = pair(score, self.lower)
        right, y, runner_y = pair(score, self.higher)
        total = x + score[self.middle] + y
        i = int(np.lexsort((right, self.middle, left, -total))[0])
        joint = np.array([left[i], self.middle[i], right[i]], "i")
        second = max(
            int(total[np.arange(len(total)) != i].max(initial=-1)),
            int(total[i] - x[i] + runner_x[i]) if runner_x[i] >= 0 else -1,
            int(total[i] - y[i] + runner_y[i]) if runner_y[i] >= 0 else -1,
        )
        gap = int(total[i] - second) if second >= 0 else -1
        paths = np.asarray([a, forward, joint], "i")
        check(self.allow[np.arange(3)[None, :], paths].all())
        check(self.smaller[paths[1:, :2], paths[1:, 1:]].all())
        check(int(score[a].sum()) >= int(total[i]) >= int(score[forward].sum()))
        return paths, np.r_[margin, gap]
