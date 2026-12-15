"""A probability law over small evidence sets and an exact solver for nested prefix utilities."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy import sparse
from scipy.special import logsumexp

from .package_kernel import kernel


@lru_cache(maxsize=48)
def catalogue(m, h):
    if not 1 <= h <= min(m, 4) or m > 32:
        raise ValueError("Check hypothesis size")
    items = np.asarray(list(combinations(range(m), h)), dtype="i")
    incidence = sparse.csr_matrix(
        (np.ones(items.size, "f"), items.ravel(), np.arange(0, items.size + 1, h, dtype="i")),
        shape=(len(items), m),
    )
    return items, incidence


def hypotheses(unary, pair, alpha, temp, h):
    n, m = unary.shape
    if pair.shape != (n, m, m) or not (temp > 0 and np.isfinite(temp + alpha)):
        raise ValueError("Check relation matrix or temperature")
    ids, incidence = catalogue(m, h)
    local = incidence @ unary.T
    z = local.T
    if h > 1 and alpha:
        edges = np.zeros_like(z)
        for i, j in combinations(range(h), 2):
            edges += pair[:, ids[:, i], ids[:, j]]
        z = z * (1 - alpha) + edges * (alpha / (h - 1))
    return z / temp


@dataclass
class Distribution:
    marked: np.ndarray
    fractional: np.ndarray
    constants: np.ndarray


def law(unary, pair, alpha=0.5, temp=1.0, prior=(0.25, 0.25, 0.25, 0.25)):
    """No requested depth or hidden chain length in the posterior."""
    unary = np.asarray(unary, dtype="d")
    n, m = unary.shape
    amount = np.broadcast_to(
        np.asarray(prior, "d"), (n, len(prior) if np.ndim(prior) == 1 else np.shape(prior)[1])
    )
    if (
        not 1 <= amount.shape[1] <= min(m, 4)
        or (amount < 0).any()
        or not np.isfinite(unary).all()
        or not np.isfinite(pair).all()
        or not np.allclose(amount.sum(1), 1.0)
    ):
        raise ValueError("Check distribution")
    marked = np.zeros_like(unary)
    frac = np.zeros_like(unary)
    constants = []
    for h in range(1, amount.shape[1] + 1):
        z = hypotheses(unary, pair, alpha, temp, h)
        c = logsumexp(z, axis=1)
        p = np.exp(z - c[:, None]) * amount[:, h - 1, None]
        c = c - np.log(np.where(amount[:, h - 1] > 0, amount[:, h - 1], 1.0))
        c[amount[:, h - 1] == 0] = np.inf
        _, incidence = catalogue(m, h)
        influence = (incidence.T @ p.T).T
        marked += influence
        frac += influence / h
        constants.append(c)
    assert np.allclose(frac.sum(1), 1.0, atol=1.0e-7)
    return Distribution(marked, frac, np.stack(constants, axis=1))


def restricted(unary, pair, columns, dist, alpha, temp, coverage):
    """Retain the original normalizers. Packages straddling discarded items are excluded."""
    n, m = columns.shape
    if not (
        0 <= coverage <= 1
        and 1 <= m <= 21
        and n == len(unary)
        and (columns >= 0).all()
        and (columns < unary.shape[1]).all()
        and (np.diff(np.sort(columns, axis=1), axis=1) > 0).all()
    ):
        raise ValueError("Invalid active set")
    a = np.take_along_axis(unary, columns, axis=1)
    b = pair[np.arange(n)[:, None, None], columns[:, :, None], columns[:, None, :]]
    blocks = []
    values = []
    for h in range(1, min(dist.constants.shape[1], m) + 1):
        ids, _ = catalogue(m, h)
        z = hypotheses(a, b, alpha, temp, h)
        w = np.exp(z - dist.constants[:, h - 1, None]) * (1 - coverage)
        if h == 1:
            w += coverage * np.take_along_axis(dist.fractional, columns, axis=1)
        blocks.append((1 << ids).sum(1))
        values.append(w)
    return np.concatenate(blocks).astype("i"), np.concatenate(values, axis=1)


def envelope(best, single, m):
    """Price-optimal sets are nested at strict vertices of the upper concave envelope."""
    stack = []
    for k in range(m + 1):
        while len(stack) > 1:
            a, b = stack[-2:]
            if (best[b] - best[a]) * (k - b) > (best[k] - best[b]) * (b - a) + 1.0e-12:
                break
            stack.pop()
        stack.append(k)
    sequence = []
    previous = 0
    for k in stack[1:]:
        current = int(single[k])
        if (previous & current) != previous:
            raise ArithmeticError("Unstable price vertex")
        sequence.extend(i for i in range(m) if current & (1 << i) and not previous & (1 << i))
        previous = current
    return sequence, stack


@dataclass
class Plans:
    selected: np.ndarray
    continuous: np.ndarray
    independent: np.ndarray
    levels: np.ndarray
    achieved: np.ndarray
    best: np.ndarray
    upper: np.ndarray
    retained: np.ndarray


def solve(unary, pair, dist, alpha, temp, columns, coverage=0.0, weights=None):
    """Column IDs are expected to be in the desired within-tie order."""
    n, m = columns.shape
    if weights is None:
        weights = np.ones(m + 1)
        weights[0] = 0
    if len(weights) != m + 1:
        raise ValueError("Expected one weight per display size")
    mask, value = restricted(unary, pair, columns, dist, alpha, temp, coverage)
    path, ind, reward, best = kernel().solve(mask, value, weights)
    order = []
    levels = np.zeros_like(ind, bool)
    for i in range(n):
        sequence, vertices = envelope(best[i], ind[i], m)
        order.append(sequence)
        levels[i, vertices] = True
    # Any competitor with t omitted addresses can gain at most their combined
    # marginal mass, and never more than the total outside package weight.
    retained = value.sum(1)
    total = (1.0 - coverage) * dist.marked + coverage * dist.fractional
    remaining = total.copy()
    np.put_along_axis(remaining, columns, 0.0, axis=1)
    potential = np.cumsum(np.sort(remaining, axis=1)[:, ::-1][:, :m], axis=1)
    upper = best.copy()
    for t in range(1, min(m, len(total[0]) - m) + 1):
        extra = np.minimum(potential[:, t - 1], np.maximum(0.0, 1.0 - retained))
        upper[:, t:] = np.maximum(upper[:, t:], best[:, :-t] + extra[:, None])
    return Plans(
        np.take_along_axis(columns, path, 1),
        np.take_along_axis(columns, np.asarray(order, int), 1),
        ind,
        levels,
        reward,
        best,
        upper,
        retained,
    )


def complete(masks, values, permutation):
    """Evaluate every prefix directly against the package representation."""
    closed = np.bitwise_or.accumulate(1 << permutation, axis=1)
    return np.column_stack(
        [
            np.zeros(len(closed)),
            *[
                (values * ((closed[:, j, None] & masks) == masks)).sum(1)
                for j in range(closed.shape[1])
            ],
        ]
    )
