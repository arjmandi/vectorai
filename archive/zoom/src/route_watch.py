"""Evaluate expanding displays on exact matches. Endpoints are half open."""

from dataclasses import dataclass

import numpy as np

from .route import defects, independent, solve


def bounds(starts):
    w = np.arange(1, starts.shape[-1] + 1)
    return np.stack((starts, starts + w), -1)


def lookup(values, positions):
    x = np.asarray(values)
    i, j = np.moveaxis(np.asarray(positions), -1, 0)
    if np.any(i > j) or np.any(i < 0) or np.any(j > x.shape[-1]):
        raise ValueError("Invalid positions")
    return np.where(i == j, 0, x[i, j - 1])


def edges(view, sizes, scope):
    """Report each forbidden left start, right end, and each cut through a quoted run."""
    v = np.asarray(view, dtype=int)
    k = len(sizes)
    if (
        k < 1
        or sizes.sum() != len(v)
        or np.any(sizes < 1)
        or np.any(np.diff(v) < 1)
        or scope.omitted(v)
    ):
        raise ValueError("A full closed offer is required")
    boundary = sizes.cumsum()[:-1]
    edge = v[boundary - 1]
    cuts = edge + 1 == v[boundary]
    left = np.r_[False, cuts & scope.left[edge]]
    right = np.r_[cuts & scope.right[edge], False]
    return left, right, np.r_[False, cuts], np.r_[cuts, False]


def additive(count):
    table = np.r_[0, np.cumsum(count)]
    return np.triu(table[None, 1:] - table[:-1, None])


@dataclass
class Score:
    match: np.ndarray
    token: np.ndarray
    amount: np.ndarray
    y: int
    borders: tuple

    @classmethod
    def from_offer(cls, view, sizes, scope, pieces, ref):
        return cls(
            pieces.responses(),
            additive(pieces.lengths),
            additive(sizes),
            len(ref),
            edges(view, sizes, scope),
        )

    @property
    def value(self):
        return 2 * self.match / max(1, self.token[0, -1] + self.y)

    def evaluate(self, plan):
        """One record for each plan. An empty screen may be indicated at any boundary."""
        p = np.asarray(plan)
        k = len(self.token)
        if p.ndim != 3 or p.shape[1:] != (k, 2) or k < 2 or np.any(p[:, -1] != [0, k]):
            raise ValueError("Expected complete routes with proper widths")
        a, b = p.transpose(2, 0, 1)
        if np.any((b - a) > np.arange(1, k + 1)):
            raise ValueError("Too many blocks in a display")
        empty = a == b
        steps = np.where(
            empty[:, :-1], True, (a[:, 1:] <= a[:, :-1]) & (b[:, 1:] >= b[:, :-1]) & ~empty[:, 1:]
        )
        same = np.all(p[:, 1:] == p[:, :-1], axis=2) | (empty[:, 1:] & empty[:, :-1])
        u = lookup(self.match, p)
        word = lookup(self.amount, p)
        term = lookup(self.token, p)
        best = np.asarray([np.max(self.match.diagonal(i)) for i in range(k)])
        gap = best[None, :] - u
        if np.any(gap < 0):
            raise ArithmeticError("An unbounded offer beat its own envelope")
        den = max(1, self.token[0, -1] + self.y)
        recovered = 2 * u / den

        def avg(z):
            return np.mean(z[:, :-1], 1)

        left, right, s, e = self.borders
        bad = (left[np.minimum(a, k - 1)] | right[b - 1]) & ~empty
        mid = (s[np.minimum(a, k - 1)] | e[b - 1]) & ~empty
        opt = solve(self.match).value
        relative = np.maximum(0, opt - u.sum(-1))
        values = dict(
            area=avg(recovered),
            crop=avg(2 * u / np.maximum(1, term + self.y)),
            first=recovered[:, 0],
            late=recovered[:, -2],
            words=avg(word),
            tokens=avg(term),
            worst=gap.max(1) * 2 / den,
            exact=avg(gap == 0),
            optimal=np.equal(opt, u.sum(-1)).astype(int),
            full=recovered[:, -1],
            regret=relative * 2 / den / (k - 1),
            lost=np.any(~steps, 1).astype(int),
            drop=(~steps).mean(1),
            cut=avg(mid),
            unsafe=avg(bad),
            once=bad.any(1).astype(int),
            empty=avg(empty),
            wait=same.mean(1),
            whole=avg(~empty & ~mid),
        )
        return values

    def accuracy(self, fields):
        """Only for estimates on the full-offer-normalized scale."""
        value = self.value
        k = len(self.match)
        cover = np.triu(np.ones((k, k), bool))
        cover[0, -1] = False
        err = fields - value
        faults, checked = defects(fields)
        spread = np.stack([np.ptp(err.diagonal(i, -2, -1), -1) for i in range(k - 1)], -1)
        view = independent(fields)
        s = 2 * self.match / max(1, self.token[0, -1] + self.y)
        ref = lookup(s, bounds(independent(s)))
        pick = lookup(s, bounds(view))
        return dict(
            mae=np.abs(err[:, cover]).mean(1),
            bias=err[:, cover].mean(1),
            full=np.abs(err[:, 0, -1]),
            violations=faults,
            checked=np.full(len(fields), checked),
            incidence=(faults > 0).astype(int),
            rate=faults / checked,
            oscillation=spread.mean(-1),
            rank_gap=(ref[None, :-1] - pick[:, :-1]).mean(1),
        )
