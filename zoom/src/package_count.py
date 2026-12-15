"""Cardinality caps on hyperedge mass when pairwise screening was inconclusive."""

from math import comb

import numpy as np

from .package_orders import catalogue, hypotheses


def sum_largest(values, count):
    if count == 0:
        return 0.0
    if len(values) <= count:
        return float(np.sum(values))
    return float(np.partition(values, -count)[-count:].sum())


def outside_counts(unary, pair, dist, cols, alpha, temp, coverage, inner, levels):
    """Residual check for one query. All size and score normalization is preserved."""
    n = unary.shape[1]
    if (
        len(unary) != 1
        or len(np.unique(cols)) != len(cols)
        or np.min(cols) < 0
        or np.max(cols) >= n
        or max(levels) > len(cols)
        or not 0 <= coverage <= 1
    ):
        raise ValueError("Check shortlist or batch")
    active = np.zeros(n, bool)
    active[cols] = True
    outside = np.flatnonzero(~active)
    order = np.cumsum(~active) - 1
    all_mass = {}
    individual = {}
    depth = dist.constants.shape[1]
    for h in range(1, depth + 1):
        ids, _ = catalogue(n, h)
        weights = (1.0 - coverage) * np.exp(
            hypotheses(unary, pair, alpha, temp, h) - dist.constants[:, h - 1, None]
        )[0]
        if h == 1:
            weights += coverage * dist.fractional[0]
        where = ~active[ids]
        which = where.sum(1)
        for u in range(1, min(h, len(outside)) + 1):
            group = which == u
            w = weights[group]
            all_mass[h, u] = np.sort(w)[::-1].cumsum()
            loc = order[ids[group][where[group]]].reshape(-1, u)
            individual[h, u] = [
                np.sort(w[(loc == j).any(1)])[::-1].cumsum() for j in range(len(outside))
            ]

    def prefix(a, length):
        return a[min(length, len(a)) - 1] if length and len(a) else 0.0

    high = inner.copy()
    for k in levels:
        for t in range(1, min(k, len(outside)) + 1):
            r = k - t
            total = 0.0
            charges = np.zeros(len(outside))
            for (h, u), s in all_mass.items():
                counts = comb(r, h - u)
                amount = counts * comb(t, u)
                if amount:
                    total += prefix(s, amount)
                    number = counts * comb(t - 1, u - 1)
                    charges += np.array([prefix(z, number) for z in individual[h, u]]) / u
            upper = inner[r] + min(total, sum_largest(charges, t))
            high[k] = max(high[k], upper)
    return high
