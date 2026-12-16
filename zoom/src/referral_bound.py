"""Exact attainable micro F1 and a certificate for one purchase order over every allowance."""

import heapq
from dataclasses import dataclass

import numpy as np


@dataclass
class Frontier:
    hits: np.ndarray
    denominator: np.ndarray
    rounds: np.ndarray
    release: np.ndarray
    deadline: np.ndarray
    mandatory: np.ndarray
    possible: np.ndarray

    @property
    def utility(self):
        return 2 * self.hits / self.denominator


def counts(panel):
    if (
        panel.ndim != 2
        or panel.shape[1] != 3
        or panel.dtype.kind not in "ui"
        or not len(panel)
        or np.any(panel < 0)
        or np.any(panel > 1000000)
        or np.any(panel[:, 1:] < 1)
        or np.any(panel[:, :1] > panel[:, 1:])
    ):
        raise ValueError("Check hits, returned and target")
    return panel.astype(np.int64)


def envelope(local, consult):
    """Use one no-op per request. A prefix of k then represents *at most* k purchases."""
    x, y = counts(local), counts(consult)
    if x.shape != y.shape or not np.array_equal(x[:, 2], y[:, 2]):
        raise ValueError("The same answer key is required")
    n = len(x)
    limits = int(x.sum()) + int(y.sum())
    if limits**2 > np.iinfo(np.int64).max // 4:
        raise ValueError("Integer product out of range")
    dh, dd = np.vstack([y[:, :2] - x[:, :2], np.zeros((n, 2), np.int64)]).T.copy()
    h0, d0 = int(x[:, 0].sum()), int(x[:, 1:].sum())
    h, d = h0, d0
    hits, den, runs, must, can = [np.zeros(n + 1, np.int64) for _ in range(5)]
    hits[0], den[0] = h, d
    release = np.ones(2 * n, int)
    deadline = np.full(2 * n, 2 * n, int)
    for k in range(1, n + 1):
        while True:
            runs[k] += 1
            g = d * dh - h * dd
            cutoff = np.partition(g, len(g) - k)[-k]
            high = g > cutoff
            extra = k - int(high.sum())
            selected = np.flatnonzero(g == cutoff)[:extra]
            a = h0 + int(dh[high].sum() + dh[selected].sum())
            b = d0 + int(dd[high].sum() + dd[selected].sum())
            residue = a * d - h * b
            if residue < 0:
                raise ArithmeticError("No-op failed to preserve the preceding value")
            if residue == 0:
                # The mandatory set includes a full tie block if it fits exactly.
                permitted = g >= cutoff
                needed = permitted if permitted.sum() == k else high
                hits[k] = a
                den[k] = b
                release[~permitted] = k + 1
                deadline[needed] = np.minimum(deadline[needed], k)
                must[k] = needed.sum()
                can[k] = permitted.sum()
                h, d = a, b
                break
            h, d = a, b
    return Frontier(hits, den, runs, release, deadline, must, can)


def schedule(release, deadline):
    """Earliest deadlines first. If impossible, return a time interval with too many jobs."""
    n = len(release)
    if (
        not n
        or deadline.shape != (n,)
        or release.shape != (n,)
        or release.dtype.kind not in "iu"
        or deadline.dtype.kind not in "iu"
        or np.any(release < 1)
        or np.any(deadline < 1)
        or np.any(release > n)
        or np.any(deadline > n)
    ):
        raise ValueError("Invalid unit jobs")
    empty = np.flatnonzero(release > deadline)
    if len(empty):
        i = int(empty[0])
        return None, (int(release[i]), int(deadline[i]), 1)
    jobs = np.argsort(release, kind="stable")
    at = 0
    ready = []
    result = []
    for t in range(1, n + 1):
        while at < n and release[jobs[at]] <= t:
            j = jobs[at]
            heapq.heappush(ready, (int(deadline[j]), int(j)))
            at += 1
        if not ready:
            return None, (t + 1, n, int(np.sum(release > t)))
        due, j = heapq.heappop(ready)
        if due < t:
            # At the first missed deadline, consecutive slots immediately before t
            # were taken by tasks with deadlines no later than due.
            lo = t
            while lo > 1 and deadline[result[lo - 2]] <= due:
                lo -= 1
            many = int(np.sum((release >= lo) & (deadline <= due)))
            if many <= due - lo + 1:
                raise ArithmeticError("No interval obstruction")
            return None, (lo, due, many)
        result.append(j)
    return np.array(result, int), None


def cumulative(local, consult, order):
    """A no-op is any dummy address n..2n-1. States use the real request indices only."""
    a, b = counts(local), counts(consult)
    n = len(a)
    if (
        a.shape != b.shape
        or not np.array_equal(a[:, 2], b[:, 2])
        or order.ndim != 1
        or order.dtype.kind not in "iu"
        or len(np.unique(order)) != len(order)
        or np.any(order < 0)
        or np.any(order >= 2 * n)
    ):
        raise ValueError("Check order or response counts")
    inc = np.vstack([b - a, np.zeros_like(a)])[order]
    total = a.sum(0) + np.cumsum(np.vstack([np.zeros((1, 3), np.int64), inc]), axis=0)
    return total[:, 0], total[:, 1] + total[:, 2]


def verify_curve(local, consult, curve):
    order, err = schedule(curve.release, curve.deadline)
    if order is not None:
        h, d = cumulative(local, consult, order[: len(local)])
        if not np.array_equal(h * curve.denominator, d * curve.hits):
            raise ArithmeticError("A nested order missed an oracle point")
    return order, err
