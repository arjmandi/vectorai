"""A query only touches a title when the policy asks for its paragraph scores."""

from dataclasses import dataclass

import numpy as np

from .library_dp import SCALE, STYLES, allocate, check, rewards
from .library_search import order, take


@dataclass
class Answers:
    views: dict
    utility: np.ndarray
    upper: np.ndarray
    opened: np.ndarray
    touched: np.ndarray
    used: np.ndarray
    work: np.ndarray

    @property
    def gap(self):
        return (self.upper - self.utility) / SCALE


def rank_local(proposal, model, origin):
    s = proposal.predict(model)
    j = order(s)
    return take(proposal.ids, j).astype("i") + origin, take(s, j)


def render(ids, share, mass, counts, levels):
    """Sort within each selected prefix by posterior marginal probability of a mark."""
    n, b, m = ids.shape
    marginal = mass[:, :, None] * np.diff(share, axis=2)
    result = {}
    for j, k in enumerate(levels):
        ok = np.arange(m) < counts[:, j, :, None]
        idx = ids[ok].reshape(n, k)
        score = marginal[ok].reshape(n, k)
        result[k] = take(idx, np.argsort(-score, axis=1, kind="stable"))
    return result


def search(
    prob, count, sizes, lookup, alpha, blend, levels=(8, 32), policy="count", tolerance=0.0, block=1
):
    """Active queries follow an independent sequence of local purchases, grouped by source."""
    p = check(prob)
    prior = check(count)
    n, b = p.shape
    sizes = np.asarray(sizes)
    fixed = type(policy) is int
    if (
        len(prior) != n
        or sizes.shape != (b,)
        or sizes.dtype.kind not in "iu"
        or sizes.min() < 1
        or (fixed and not 1 <= policy <= b)
        or (not fixed and policy not in STYLES)
        or type(block) is not int
        or block < 1
        or not levels
        or len(set(levels)) != len(levels)
        or any(type(k) is not int or k < 1 for k in levels)
    ):
        raise ValueError("Check opening policy, input sizes or requested scales")
    k = max(levels)
    sequence = order(p)
    prob_sorted = take(p, sequence)
    todo = np.arange(n)
    opened = np.zeros(n, "i")
    work = np.zeros(n, "i")
    used = np.zeros((n, len(levels)), "i")
    touched = np.zeros((n, b), bool)
    gain = np.zeros_like(used, dtype="i8")
    upper = np.zeros_like(gain)
    views = {lvl: np.empty((n, lvl), "i") for lvl in levels}
    ids = np.empty((n, 0, k), "i")
    complete = np.zeros((n, 0, k + 1))
    fraction = np.zeros_like(complete)
    width = 0
    while len(todo):
        if width == b:
            raise ArithmeticError("Unresolved after draining library")
        target = policy if fixed else min(b, width + block)
        sources = sequence[todo, width:target]
        nq, c = sources.shape
        rows, offsets = [], []
        selected = np.empty((nq, c, k), "i")
        for book in np.unique(sources):
            r, col = np.nonzero(sources == book)
            if np.any(touched[todo[r], book]):
                raise ArithmeticError("Repeated record")
            touched[todo[r], book] = True
            work[todo[r]] += sizes[book]
            addr, logit = lookup(int(book), todo[r])
            if (
                addr.ndim != 2
                or len(addr) != len(r)
                or addr.shape != logit.shape
                or addr.shape[1] < k
                or addr.dtype.kind not in "iu"
            ):
                raise ValueError("Check local answer")
            selected[r, col] = addr[:, :k]
            rows.append(logit)
            offsets.append(r * c + col)
        row = np.concatenate(rows)
        idx = np.concatenate(offsets)
        result = rewards(row, prior[todo[idx // c]], alpha, k)
        inverse = np.empty_like(idx)
        inverse[idx] = np.arange(len(idx))
        ids = np.concatenate([ids, selected], axis=1)
        whole, part = [a[inverse].reshape(nq, c, k + 1) for a in result]
        complete = np.concatenate([complete, whole], axis=1)
        fraction = np.concatenate([fraction, part], axis=1)
        width = target
        value = allocate(
            prob_sorted[todo],
            prior[todo],
            complete,
            fraction,
            blend,
            levels,
            "count" if fixed else policy,
        )
        done = np.ones(nq, bool) if fixed else value.stop(tolerance)
        if done.any():
            u = todo[done]
            got = value.counts[done]
            opened[u] = width
            used[u] = (got > 0).sum(2)
            gain[u] = value.gain[done]
            upper[u] = value.ceiling[done]
            new = render(ids[done], fraction[done], prob_sorted[u, :width], got, levels)
            for lvl in levels:
                views[lvl][u] = new[lvl]
        todo = todo[~done]
        if len(todo):
            ids = ids[~done]
            fraction = fraction[~done]
            complete = complete[~done]
    if not np.all(opened == touched.sum(1)):
        raise ArithmeticError("Reads do not match receipts")
    return Answers(views, gain, upper, opened, touched, used, work)
