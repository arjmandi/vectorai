"""Price-optimal release indices for whole-span coverage under attractive Markov laws."""

from dataclasses import dataclass
from operator import index

import numpy as np

from .claim_mask import Requirements
from .native import extension


@dataclass
class Work:
    calls: int
    visits: int
    traversed: int
    removed: int
    groups: int
    pending: int
    midpoints: int
    depth: int
    peak: int
    log_bound: float
    largest: float
    highest: float

    @property
    def bound(self):
        return float(-np.expm1(-self.log_bound))


@dataclass
class Schedule:
    order: np.ndarray
    ends: np.ndarray
    costs: np.ndarray
    log_mass: np.ndarray
    log_price: np.ndarray

    @property
    def nbytes(self):
        return sum(x.nbytes for x in vars(self).values())

    def at(self, k):
        a = np.zeros(len(self.order), bool)
        a[self.order[: self.ends[k]]] = True
        return a

    def change(self, previous, current):
        """Positions to flip when travelling between two indices in either direction."""
        start, stop = sorted((self.ends[previous], self.ends[current]))
        return self.order[start:stop]

    def locate(self, price):
        if not np.isfinite(price) or price < 0:
            raise ValueError("Nonnegative finite price required")
        if price == 0:
            return len(self.log_price)
        v = np.searchsorted(self.log_price[::-1], np.log(price), side="right")
        return len(self.log_price) - v

    def open(self, price):
        return self.at(self.locate(price))

    def indices(self, caps):
        if not np.all(np.asarray(caps) >= 0):
            raise ValueError("Nonnegative limits required")
        return np.searchsorted(self.costs, caps, side="right") - 1

    def display(self, caps):
        return np.stack([self.at(i) for i in self.indices(caps)])


def one(law: Requirements, mu):
    """Solve log F(A) - mu c(A) without constructing any other price."""
    return extension("claim_anchor").single(law.p, law.q, law.cost, float(mu))[0]


def solve(law: Requirements, depth=None):
    k = -1 if depth is None else index(depth)
    if depth is not None and (isinstance(depth, (bool, np.bool_)) or k < 0):
        raise ValueError("Expected a nonnegative depth")
    rates, *count = extension("claim_anchor").compile(law.p, law.q, law.cost, k)
    return rates, Work(*count)


def curve(law: Requirements, rates, log=False):
    """For log=True prices trade against log probability. Otherwise use probability."""
    return Schedule(*extension("claim_anchor").hull(rates, law.cost, log))


def prices(law: Requirements, depth=None, log=False):
    rates, w = solve(law, depth)
    return curve(law, rates, log), w
