"""Equivalent numerical output contracts for continuous and bounded ranges of prices."""

import numpy as np

from .native import extension

METHODS = ("direct", "first", "second", "scan", "tree", "reduced", "sparse", "short", "branch")
RESTRICTED = {"reduced", "sparse", "short", "branch"}
FLOOR = -2.0
STEPS = (1, 3, 9, 33, 65, 257)


def prices():
    seq = [0.0, FLOOR, 6.0]
    for depth in range(1, 9):
        for j in range(1, 2**depth, 2):
            v = FLOOR + j * 8.0 / (2**depth)
            if v != 0.0:
                seq.append(v)
    if len(set(seq)) != 257 or len(seq) != 257:
        raise ArithmeticError("Price schedule duplicated")
    return tuple(seq)


class Solver:
    def __init__(self, name, values, ptr, floor=FLOOR):
        if name not in METHODS:
            raise ValueError("Check algorithm")
        self.name = name
        self.floor = floor if name in RESTRICTED else -np.inf
        self.kernel = extension("rates")
        self.gate = extension("rates_gate")
        self.ptr = ptr
        self.nbytes = ptr.nbytes
        self.rollup = 0
        if name in ("direct", "first", "second"):
            self.values = values
            self.nbytes += values.nbytes
            if name != "direct":
                self.limits = self.gate.prepare(values, ptr, name == "second")
                self.nbytes += self.limits.nbytes
            return
        if name == "reduced":
            self.search = self.kernel.Reduced(values, ptr, floor)
            self.nbytes = self.search.nbytes
            del self.ptr
            return
        if name in ("short", "branch"):
            count, self.indices = self.kernel.direct(values, ptr, floor)
            values = values.ravel()[self.indices].reshape(-1, 2)
            self.ptr = count // 2
            self.nbytes += self.indices.nbytes
        levels = self.kernel.field(values, self.ptr)[0]
        if name == "sparse":
            self.thin = self.kernel.trim(levels, ptr, floor)
            self.nbytes = sum(a.nbytes for a in self.thin)
            del self.ptr
        elif name in ("tree", "branch"):
            self.search = self.kernel.Tree(levels, self.ptr)
            self.nbytes += self.search.nbytes - self.ptr.nbytes + 4
            del self.ptr
        else:
            self.levels = levels
            self.nbytes += levels.nbytes

    def read(self, price):
        if price < self.floor:
            raise ValueError("Below the supported floor")
        if self.name == "direct":
            return self.kernel.direct(self.values, self.ptr, price)
        if self.name in ("first", "second"):
            a, b, n = self.gate.read(self.values, self.ptr, self.limits, price)
            self.rollup += n
            return a, b
        if self.name == "reduced":
            return self.search.read(price)
        if self.name == "sparse":
            return self.kernel.sparse(*self.thin, self.floor, price)
        if self.name in ("tree", "branch"):
            a, b, n = self.search.read(price)
            if n > len(a) - 1 + 2 * len(b):
                raise ArithmeticError("Visit limit exceeded")
            self.rollup += n
        else:
            a, b = self.kernel.read(self.levels, self.ptr, price)
        return a, self.indices[b] if self.name in ("short", "branch") else b
