"""Protect the best price prefix at every setting instead of exposing near-tie errors."""

from dataclasses import dataclass

import numpy as np

from .native import extension
from .passage_paths import Paths, solve


@dataclass
class Certificate:
    step: int
    order: np.ndarray
    cuts: np.ndarray
    rates: np.ndarray
    prices: np.ndarray
    maximum: float
    witness: float
    position: int
    raw: float
    credit: np.ndarray

    def choose(self, p):
        """At a supporting slope choose the lower-cost available endpoint."""
        if not np.isfinite(p):
            raise ValueError("Check price")
        k = self.cuts[(self.rates > p).sum()]
        return self.order[:k]


def check(state, cost):
    c = np.asarray(cost, "d")
    value = state.values
    if c.shape != state.credit.shape:
        raise ValueError("Check unit costs")
    peak, ends, slopes, price, i = extension("pooled_bound").calculate(
        c[state.order], value, state.credit[state.order]
    )
    return Certificate(
        state.round,
        state.order,
        ends,
        slopes,
        state.slope,
        peak,
        price,
        i,
        state.worst,
        state.credit,
    )


def release(prior, delta, counts, cost, steps=24, tolerance=0.005, adaptive=True):
    """Check all settings. Return unresolved status instead of forcing a certificate."""
    if not 0 <= tolerance <= 1:
        raise ValueError("Invalid tolerance")
    law = Paths(prior, delta, counts)
    state = None
    for s in solve(law, cost, 1.0, steps):
        if adaptive:
            state = check(s, cost)
            if state.maximum <= tolerance:
                return state, True
    if not adaptive:
        state = check(s, cost)
    return state, state.maximum <= tolerance
