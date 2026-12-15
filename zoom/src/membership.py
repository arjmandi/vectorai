"""Distinct-string membership and the optimal sequence of releases for a unit price."""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .enumeration import normalize
from .native import extension

METHODS = ("any", "core", "span", "independent", "count")


@lru_cache(maxsize=131072)
def atoms(token):
    return tuple(normalize(token).split())


def vocabulary(words):
    """Allow a word to yield zero, one or several normalized terms."""
    keys = {}
    flattened = []
    pos = [0]
    for word in words:
        for t in atoms(word):
            flattened.append(keys.setdefault(t, len(keys)))
        pos.append(len(flattened))
    return np.asarray(pos, np.int32), np.asarray(flattened, np.int32)


def endpoints(raw, temperature=1.0, fee=0.0):
    """Closed path scores for a two-output reader or independent/tag chain logits."""
    x = np.asarray(raw, dtype=np.float64)
    if (
        x.ndim != 2
        or not len(x)
        or x.shape[1] not in (2, 3)
        or not np.isfinite(x).all()
        or not math.isfinite(fee)
        or not 0 < temperature < math.inf
    ):
        raise ValueError("Check endpoint inputs")
    if x.shape[1] == 3:
        c = (x[:, 2] - x[:, 0]).cumsum()
        out = np.column_stack((x[:, 1] - x[:, 0] - c, c))
    else:
        out = x.copy(order="C")
    out[:, 0] -= fee
    out /= temperature
    if not np.isfinite(out).all():
        raise ValueError("Unrepresentable scores")
    return out


@dataclass(frozen=True)
class Schedule:
    """The string at position i is displayed if and only if price < release[i]."""

    order: np.ndarray
    release: np.ndarray
    minimum: float

    def choose(self, price):
        if not self.minimum <= price < math.inf:
            raise ValueError("Recompile for this price")
        count = int(np.searchsorted(-self.release, -price, side="left"))
        return self.order[:count]


def prices(values, empty, minimum=0.0):
    m = np.asarray(values, float)
    if (
        m.ndim != 1
        or not 0 <= empty <= 1
        or not 0 <= minimum <= 1
        or not np.all((0 <= m) & (m <= 1))
    ):
        raise ValueError("Expected finite probabilities and a minimum price")
    ids = np.argsort(-m, kind="stable")
    releases = m[ids]
    if len(m) and releases[0] > empty:
        releases[0] = np.inf
    elif len(m) > 1:
        # Keep the no-answer alternative on every exact tie. A block can enter at once.
        # Accumulate the surplus above 'empty' before dividing to reduce cancellation.
        surplus = releases.copy()
        surplus[0] -= empty
        threshold = np.max(np.cumsum(surplus)[1:] / np.arange(1, len(m)))
        releases = np.minimum(releases, threshold)
    elif len(m):
        releases[0] = 0.0
    return Schedule(ids, releases, minimum)


@dataclass(frozen=True)
class Panel:
    spans: np.ndarray
    table: np.ndarray
    empty: float
    logz: float
    work: dict
    minimum: float
    null_min: float

    def probabilities(self, method="any", null=1.0):
        if method not in METHODS or not self.null_min <= null < math.inf:
            raise ValueError("Unsupported score or null weight")
        p = self.table[:, METHODS.index(method)]
        # Reweight the unnormalized mass of the empty collection before making a decision.
        den = null * self.empty - math.expm1(-self.logz)
        return np.minimum(p / den, 1.0), min(1.0, null * self.empty / den)

    def plan(self, method="any", null=1.0):
        return prices(*self.probabilities(method, null), self.minimum)

    def select(self, price, method="any", null=1.0):
        return self.spans[self.plan(method, null).choose(price)]


def solve(scores, tokens, minimum=0.05, null_min=1.0, dense=False, exact=True):
    ptr, ids = tokens
    result = extension("membership").solve(
        np.ascontiguousarray(scores, "d"),
        np.ascontiguousarray(ptr, np.int32),
        np.ascontiguousarray(ids, np.int32),
        minimum,
        null_min,
        dense,
        exact,
    )
    fields = [result.pop(k) for k in ("spans", "table", "empty", "logz")]
    return Panel(*fields, result, minimum, null_min)
