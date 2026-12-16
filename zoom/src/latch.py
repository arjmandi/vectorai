"""Commit a quotation boundary as soon as both optimal paths include it."""

import numpy as np

from .native import extension
from .rates import exact
from .rates_clock import FLOOR, Solver, prices

OLD = ("second", "tree", "reduced", "short")
NEW = ("online", "restart", "compiled", "trim_restart", "trim_compiled")
MODES = ("common", "independent")
RANGE = frozenset(("reduced", "short", "trim_restart", "trim_compiled"))
FIELDS = frozenset(("tree", "short", "compiled", "trim_compiled"))
TURNS = 5


def commits(weights, price):
    """Yield (time of commitment, permanent address) without retaining old scores."""
    p = exact(price)
    latest = -1
    key = 0
    size = 0
    for j, a in enumerate(weights):
        size += 1
        value = exact(a)
        if latest == -1:
            latest, key = j, value
        elif (latest ^ j) & 1:
            if key + value > p:
                yield j, latest
                latest, key = j, value
        elif value > key:
            latest, key = j, value
    if size % 2:
        raise ValueError("An opening or a closing is missing")
    if latest >= 0 and latest & 1:
        yield size, latest


def schedule(mode, fold, count, limit=None):
    if mode not in MODES or type(fold) is not int or not 0 <= fold < 10 or count <= 0:
        raise ValueError("Invalid trial")
    menu = np.asarray(prices(), "d")
    n = len(menu)
    if n != 257 or (limit is not None and not 1 <= limit <= n):
        raise ValueError("Invalid price menu")
    take = n if limit is None else limit
    if mode == "common":
        return menu[:take, None]
    # A nonzero multiplier mod 257 permutes the same fees independently in each row.
    g = np.random.default_rng(7466 + fold)
    start = g.integers(0, n, size=count)
    stride = g.integers(1, n, size=count)
    return menu[(start + np.arange(take)[:, None] * stride) % n]


def available(mode):
    if mode not in MODES:
        raise ValueError("Choose common or independent prices")
    return OLD + NEW if mode == "common" else NEW


class Reader:
    def __init__(self, x, ptr, name):
        self.name = name
        self.rollup = 0
        self.ops = extension("latch")
        if name in OLD:
            self.data = Solver(name, x, ptr)
            self.space = self.allocated = self.data.nbytes
        elif name == "online":
            self.data = x, ptr
            self.space = self.allocated = x.nbytes + ptr.nbytes
        elif name in NEW:
            floor = FLOOR if name in RANGE else -np.inf
            self.data = self.ops.Index(x, ptr, name in FIELDS, floor)
            self.space = self.data.bytes(False)
            self.allocated = self.data.bytes(True)
        else:
            raise ValueError("Unknown algorithm")

    def read(self, costs):
        if self.name in OLD:
            if costs.shape != (1,):
                raise ValueError("Only one price allowed")
            result = self.data.read(float(costs[0]))
            self.rollup = self.data.rollup
            return result
        if self.name == "online":
            ptr, ids, n = self.ops.online(*self.data, costs)
        else:
            ptr, ids, n = self.data.read(costs)
        self.rollup += n
        return ptr, ids


def schedule_check(field, ptr, fees):
    """Independent, unpruned read of all events for a different fee on every row."""
    if fees.shape != (len(ptr) - 1,) or field.shape != (ptr[-1], 2):
        raise ValueError("Invalid price panel")
    active = field > np.repeat(fees, np.diff(ptr))[:, None]
    ids = np.flatnonzero(active).astype("i")
    count = np.searchsorted(ids, 2 * ptr).astype("i")
    return count, ids
