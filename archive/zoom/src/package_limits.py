"""Tighter bounds on missing support mass from the pair marginals of a set law."""

from dataclasses import dataclass

import numpy as np

from .package_kernel import kernel
from .package_orders import Distribution


@dataclass
class Material:
    dist: Distribution
    single: np.ndarray
    pair: np.ndarray

    def rows(self, mask):
        d = self.dist
        return Material(
            Distribution(d.marked[mask], d.fractional[mask], d.constants[mask]),
            self.single[mask],
            self.pair[mask],
        )


def measure(unary, pair, alpha, temp, prior=(0.25, 0.25, 0.25, 0.25), second=True):
    n = len(unary)
    weight = np.asarray(prior, float)
    if weight.ndim == 1:
        weight = np.broadcast_to(weight, (n, len(weight)))
    if not np.all(np.isfinite(pair)) or not np.allclose(
        pair, np.transpose(pair, (0, 2, 1)), rtol=0.0, atol=1.0e-12
    ):
        raise ValueError("Expected finite undirected interaction scores")
    stats, links, z = kernel(True).posterior(unary, pair, weight, alpha, temp, second)
    return Material(Distribution(stats[:, 0], stats[:, 1], z), stats[:, 2], links)


def leading(x, limit):
    """Sum the k largest entries for every k from zero to limit, along the last axis."""
    y = np.sort(x, axis=-1)[..., ::-1][..., :limit].cumsum(-1)
    return np.concatenate([np.zeros((*x.shape[:-1], 1)), y], axis=-1)


def strongest(values, count):
    if count == 0:
        return np.zeros(len(values))
    if count >= values.shape[1]:
        return values.sum(-1)
    return np.partition(values, -count, axis=1)[:, -count:].sum(1)


def refine(plan, material, active, levels, coverage=0.0):
    """Bound independent attacks by splitting interactions between the retained and outside sets.

    The constant single-address rewards include the fractional-credit objective.
    All packages here have positive mass and at most four members.
    """
    n, m = active.shape
    d = material.dist
    total = d.marked.shape[1]
    if (
        len(plan.best) != n
        or (active < 0).any()
        or (active >= total).any()
        or not 0 <= coverage <= 1
        or not 1 <= min(levels) <= max(levels) <= m
        or material.pair.shape != (n, 4, total, total)
        or (np.diff(np.sort(active, axis=1), axis=1) == 0).any()
    ):
        raise ValueError("Check proof domain")
    outside = np.ones_like(d.marked, bool)
    np.put_along_axis(outside, active, False, axis=1)
    ids = np.column_stack([active, np.nonzero(outside)[1].reshape(n, total - m)])
    first = np.take_along_axis(
        (1.0 - coverage) * material.single + coverage * d.fractional, ids, axis=1
    )
    bound = plan.upper.copy()
    if m == total:
        return bound
    if 1 in levels:
        bound[:, 1] = first.max(1)
    rows = np.arange(n)[:, None, None]
    for small, offset in ((True, 2), (False, 0)):
        keep = [x for x in levels if 2 <= x <= 3] if small else [x for x in levels if x > 3]
        if not keep:
            continue
        end = max(keep)
        # alpha-admissible reward of an outside member charged toward insiders.
        inside = (1.0 - coverage) * material.pair[rows, offset, ids[:, m:, None], ids[:, None, :m]]
        # Its fractional share when both endpoints are outside. Symmetric
        # splitting on the whole candidate set also gives a second upper bound.
        both = (1.0 - coverage) * material.pair[rows, offset + 1, ids[:, :, None], ids[:, None, :]]
        inserted = leading(inside, end)
        shared = leading(both[:, :, :m], end)
        other = leading(both[:, :, m:], end)
        for k in keep:
            q = plan.best[:, k].copy()
            for t in range(1, min(k, total - m) + 1):
                r = k - t
                extra = first[:, m:] + inserted[:, :, r] + other[:, m:, t - 1]
                upper = plan.best[:, r] + strongest(extra, t)
                outer = first[:, m:] + shared[:, m:, r] + other[:, m:, t - 1]
                cap = strongest(outer, t)
                if r:
                    inner = first[:, :m] + shared[:, :m, r - 1] + other[:, :m, t]
                    cap += strongest(inner, r)
                q = np.maximum(q, np.minimum(upper, cap))
            bound[:, k] = np.minimum(bound[:, k], q)
    return np.maximum(bound, plan.best)
