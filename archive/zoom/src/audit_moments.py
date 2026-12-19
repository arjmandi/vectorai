"""Analytic bill variance for a zero-failure inspection audit. Two sweeps over event times."""

from dataclasses import dataclass

import numpy as np

from .finite_audit import position


@dataclass
class Price:
    mean: float
    sd: float
    risk_mean: float
    risk_sd: float


def moments(last, question, rank, fee, rule, pairs=False):
    """Average and standard deviation of *total* bill and *number* omitted, over all draws.

    Each candidate is purchased if scheduled by the maximum deadline in the sample
    or if its owner is sampled. Conditional on the maximum being <= t, all subsets
    of size s from the eligible owners are equally likely. Difference two truncated
    moments at each t to charge the exact prefix once, including all ties.
    """
    if (
        rule.allowed != 0
        or len(last) != rule.n
        or len(question) != len(rank)
        or rank.shape != fee.shape
    ):
        raise ValueError("Invalid maximum audit")
    n, s = rule.n, rule.audit
    if pairs:
        v = rank > 0
        pos = rank[v, None]
        cost = fee[v, None].astype(float)
    else:
        pos, cost = rank, fee.astype(float)
    if n != len(pos) or (fee < 0).any() or (rank < 0).any() or (last < 0).any():
        raise ValueError("Invalid prices")
    times, counts = np.unique(last, return_counts=True)
    total = counts.cumsum()
    # P(first inspected in descending order > n-g). Sum from the small tail.
    tails = np.r_[np.cumsum(position(n, s, 0)[::-1])[::-1], 0.0]
    cdf = np.minimum(1, tails[n - total + 1])
    cdf[-1] = 1.0
    mass = np.diff(cdf, prepend=0.0)
    missing = len(question) - np.searchsorted(np.sort(question), times, "right")
    error = np.dot(mass, missing)
    error_sd = np.sqrt(np.dot(mass, (missing - error) ** 2))
    loc = np.argsort(pos, axis=1, kind="stable")
    val = np.take_along_axis(cost, loc, 1)
    steps = np.take_along_axis(pos, loc, 1)
    base = np.bincount(rank.ravel(), weights=fee.ravel()).cumsum()[times]
    # At t, contributions from an eligible owner are (sum_{j: rank_j>t} c_j)^r,
    # for r=1,2. A cross term disappears at the earlier of the two positions.
    end = np.searchsorted(times, steps, "left")
    suffix = np.cumsum(val[:, ::-1], axis=1)[:, ::-1]
    inc = val * (2 * suffix - val)
    width = len(times)

    def truncated(before):
        side = "right" if before else "left"
        begin = np.searchsorted(times, last, side)[:, None]
        valid = begin < end
        left = np.broadcast_to(begin, valid.shape)[valid]
        right = end[valid]

        def accumulate(w):
            weight = w[valid]
            z = np.bincount(left, weights=weight, minlength=width + 1) - np.bincount(
                right, weights=weight, minlength=width + 1
            )
            return np.cumsum(z)[:width]

        a = accumulate(val)
        b = accumulate(inc)
        size = total - counts if before else total
        prob = np.r_[0.0, cdf[:-1]] if before else cdf
        mu = a / np.maximum(size, 1) * s
        # The variance of the sum of s draws without replacement.
        var = (
            s
            * np.maximum(size - s, 0)
            / np.maximum(size - 1, 1)
            * np.maximum(0, (b - a * a / np.maximum(size, 1)) / np.maximum(size, 1))
        )
        return prob, base + mu, var

    u0, m0, v0 = truncated(True)
    u1, m1, v1 = truncated(False)
    mean = (u1 * m1 - u0 * m0).sum()
    terms = u1 * (v1 + (m1 - mean) ** 2) - u0 * (v0 + (m0 - mean) ** 2)
    if terms.sum() < -1e-12 * max(1, mean * mean):
        raise ArithmeticError("Negative total variance")
    return Price(mean, np.sqrt(max(0, terms.sum())), error, error_sd)
