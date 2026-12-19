"""Independent match, legal-display and error diagnostics for natural quotation screens."""

from dataclasses import dataclass

import numpy as np
from rapidfuzz.distance import LCSseq

from .quotation_flow import Process, intervals, totals
from .quotation_order import contiguous, search, validate
from .subview import Pieces


def verify_monotone(value, tol=0.0):
    n = value.shape[-1]
    bit = 1
    while bit < n:
        table = value.reshape(-1, 2, bit)
        if np.any(table[:, 0, :] > table[:, 1, :] + tol):
            raise ArithmeticError("Adding a run loses credit")
        bit *= 2


def fragments(mask):
    return np.bitwise_count(mask & ~(mask << 1))


@dataclass
class Answers:
    match: np.ndarray
    word: np.ndarray
    token: np.ndarray
    target: int
    q: object
    cap: np.ndarray
    path: np.ndarray
    focus: np.ndarray
    best: np.ndarray
    verified: int

    @classmethod
    def make(cls, pieces, target, q, cap, rng, submitted):
        r = len(q.sizes)
        if len(pieces) != r or not np.array_equal(list(map(len, pieces)), q.term):
            raise ValueError("Check piece-word counts")
        book = {}
        text = [book.setdefault(w, len(book)) for part in pieces for w in part]
        ref = [book.get(w, -1) for w in target]
        match = q.exact(text, ref)
        verify_monotone(match)
        exact = Pieces.from_terms(text, ref, q.term)
        if not np.array_equal(exact.responses(), match[intervals(r)]):
            raise ArithmeticError("Interval diagnostic failed")
        free = search(q.sizes, cap, match)
        bounded, objective = contiguous(q.sizes, cap, exact.responses())
        if objective != match[bounded].sum() or objective > free.value:
            raise ArithmeticError("Illegal hindsight path")
        plan = np.asarray(submitted)
        fixed = np.r_[free.masks, bounded]
        if r <= 7:
            test = np.arange(1 << r)
        else:
            test = np.unique(
                np.r_[
                    fixed,
                    plan[:, [0, (len(cap) - 1) // 2, -2]].ravel(),
                    rng.integers(0, 1 << r, 16),
                ]
            )
        for m in test.tolist():
            x = [w for j, s in enumerate(pieces) if m & (1 << j) for w in s]
            if LCSseq.similarity(x, target) != match[m]:
                raise ArithmeticError("Independent source check failed")
        return cls(
            match,
            totals(q.sizes),
            totals(q.term),
            len(target),
            q,
            cap,
            free.masks,
            bounded,
            free.envelope,
            len(test),
        )

    @property
    def denom(self):
        return max(1, self.target + self.token[-1])

    @property
    def value(self):
        return 2 * self.match.astype(float) / self.denom

    def hindsight(self):
        return np.stack((self.path, self.focus))

    def completion(self):
        r = len(self.q.sizes)
        return Process.from_grid(self.value[intervals(r)]).capture(np.eye(r))

    def metrics(self, plan):
        validate(self.q.sizes, self.cap, plan)
        score = self.match[plan]
        recovery = score * 2.0 / self.denom
        width = self.word[plan]
        count = self.token[plan]
        gap = self.best[None, :] - score
        if gap.min() < 0 or np.any(score.sum(1) > self.match[self.path].sum()):
            raise ArithmeticError("Invalid hindsight superiority")

        def avg(z):
            return z[:, :-1].mean(1)

        return dict(
            area=avg(recovery),
            crop=avg(2 * score / np.maximum(count + self.target, 1)),
            first=recovery[:, 0],
            late=recovery[:, -2],
            full=recovery[:, -1],
            words=avg(width),
            tokens=avg(count),
            quotes=avg(np.bitwise_count(plan)),
            groups=avg(fragments(plan)),
            disjoint=avg(fragments(plan) > 1),
            exact=avg(gap == 0),
            complete=(gap.max(1) == 0).astype(float),
            worst=gap.max(1) * 2 / self.denom,
            regret=(self.match[self.path[:-1]].mean() - avg(score)) * 2 / self.denom,
            empty=avg(plan == 0),
            wait=(plan[:, 1:] == plan[:, :-1]).mean(1),
            start=(plan[:, 0] > 0).astype(float),
            utilization=avg(width / self.cap),
            lost=np.any(plan[:, :-1] & ~plan[:, 1:], axis=-1).astype(int),
        )

    def errors(self, values):
        r = len(self.q.sizes)
        active = np.arange(1, (1 << r) - 1, dtype=np.int32)
        outside = active[fragments(active) > 1]
        delta = values - self.value
        verify_monotone(values, 1.0e-7)

        def mean(v, mask):
            return v[:, mask].mean(1) if len(mask) else np.full(len(v), np.nan)

        return dict(
            mae=mean(np.abs(delta), active),
            bias=mean(delta, active),
            mse=mean(np.square(delta), active),
            disjoint_mae=mean(np.abs(delta), outside),
            disjoint_bias=mean(delta, outside),
            full=np.abs(delta[:, -1]),
        )
