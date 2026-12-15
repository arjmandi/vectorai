"""Directed implications for showing contiguous source words. Marker detection is heuristic."""

import re
from dataclasses import dataclass

import numpy as np

from .excerpt_kernel import kernel
from .word_graph import STRIP

CAUTION = frozenset(
    "not no never neither unless only without except pending still alleged allegedly alleges claimed claims disputed denied denies failed however although".split()
)
EXTENDED = CAUTION | frozenset(
    "cannot none nor nobody nothing despite until before after may might could would should shouldnt alleged allegation allegations claim argues argued reportedly potentially possible possibly apparently if conditional subject limited limitation while but yet unclear uncertain tentative proposed partially dismissed reversed withdrawn vacated stayed appealed".split()
)


def cues(terms, extended=False):
    inventory = EXTENDED if extended else CAUTION
    contractions = re.compile(r"n['’]t\b", re.I)
    return np.array(
        [
            STRIP.sub("", word.lower()) in inventory or bool(extended and contractions.search(word))
            for word in terms
        ],
        bool,
    )


@dataclass(frozen=True)
class Scope:
    # Each edge i separates words i and i+1. right[i] requires the right word
    # when the left is displayed. left[i] means the converse.
    right: np.ndarray
    left: np.ndarray

    def __post_init__(self):
        if (
            self.right.ndim != 1
            or self.right.shape != self.left.shape
            or self.right.dtype != bool
            or self.left.dtype != bool
        ):
            raise ValueError("Invalid implication arrays")

    @classmethod
    def from_cues(cls, markers, lengths, radius=None, shoulders=0):
        markers = np.asarray(markers, bool)
        lengths = np.asarray(lengths)
        n = len(markers)
        if (
            markers.ndim != 1
            or not n
            or lengths.ndim != 1
            or not np.issubdtype(lengths.dtype, np.integer)
            or (lengths < 1).any()
            or lengths.sum() != n
            or (radius is not None and (not isinstance(radius, int) or radius < 0))
            or not isinstance(shoulders, int)
            or shoulders < 0
        ):
            raise ValueError("Invalid intervals or sentence sizes")
        right = np.zeros(n - 1, bool)
        left = np.zeros(n - 1, bool)
        begin = 0
        for end in lengths.cumsum():
            positions = begin + np.flatnonzero(markers[begin:end])
            if len(positions):
                if radius is None:
                    right[begin : min(end - 1, positions[-1] + shoulders)] = True
                    left[max(begin, positions[0] - shoulders) : end - 1] = True
                else:
                    for m in positions:
                        right[max(begin, m - radius) : min(end - 1, m + shoulders)] = True
                        left[max(begin, m - shoulders) : min(end - 1, m + radius)] = True
            begin = end
        return cls(right, left)

    @property
    def n(self):
        return len(self.left) + 1

    def omitted(self, ids):
        x = np.zeros(self.n, bool)
        x[list(ids)] = True
        return int((x[:-1] & ~x[1:] & self.right).sum() + (x[1:] & ~x[:-1] & self.left).sum())

    def coefficients(self, u, g, ratio_floor=0.0, denominator=0.0):
        """An exact finite penalty in real arithmetic. Declared floor must be feasible."""
        u, g = np.asarray(u, float).copy(), np.asarray(g, float).copy()
        if u.shape != (self.n,) or g.shape != (self.n - 1,) or denominator < 0:
            raise ValueError("Invalid utility")
        cap = np.maximum(u, 0).sum() + np.maximum(g, 0).sum()
        penalty = 1.0 + cap - min(0.0, ratio_floor) * denominator
        if not (
            np.isfinite(u).all()
            and np.isfinite(g).all()
            and np.isfinite([ratio_floor, denominator, penalty]).all()
        ):
            raise ValueError("Invalid penalty")
        u[:-1] -= penalty * self.right
        u[1:] -= penalty * self.left
        g += penalty * (self.right.astype(int) + self.left)
        return u, g

    def select(self, u, g, cap, runs, minimum, offset, fee, required=(), algorithm=2):
        """Maintain an already feasible set H and optimize exactly conditional on H."""
        if self.omitted(required) or offset <= 0 or fee < 0:
            raise ValueError("Initial choice must be closed, offset positive and fee nonnegative")
        mask = np.zeros(self.n, bool)
        mask[list(required)] = True
        count = int(mask[0]) + (mask[1:] & ~mask[:-1]).sum()
        initial = (
            np.asarray(u)[mask].sum() + np.asarray(g)[mask[:-1] & mask[1:]].sum() - count * fee
        )
        v, w = self.coefficients(u, g, initial / (offset + mask.sum()), offset + cap)
        answer = kernel().optimize(v, w, cap, runs, minimum, offset, fee, required, algorithm)
        if self.omitted(answer[0]):
            raise ArithmeticError("An implication was broken")
        return answer

    def read(self, scores, aims, budgets=(48, 144), free=False, algorithm=2):
        choices = []
        for j, (cfg, cap) in enumerate(zip(aims, budgets, strict=True)):
            u, g = cfg.scores(scores[:, 0 if j == 0 and not cfg.copy else 1])
            base = () if free or not choices else choices[-1][0]
            choices.append(
                self.select(u, g, cap, cfg.runs, cfg.least, cfg.target, cfg.fee, base, algorithm)
            )
        return choices
