"""A streaming chapter locator. The supplied book stays open between calls."""

import re

import numpy as np

from .glimpse_read import CAPS, DIRECT, STAGES, keys, reader
from .native import extension
from .portrait import ensure

ENDS = tuple(
    re.compile(r"\s*+(?:\S++\s*+){" + str(k - last) + "}")
    for k, last in zip(CAPS[:-1], (0, *CAPS[:-2]), strict=True)
)
WORK = ("short", "full", "adaptive")


def cut(text, j, pos):
    if j == len(ENDS):
        return len(text)
    m = ENDS[j].match(text, pos)
    return len(text) if m is None else m.end()


class Service:
    def __init__(self, book, method, coef=None, first=0, gap=-1.0):
        ensure(method in (*DIRECT, *STAGES))
        if method in STAGES:
            a, b = STAGES[method]
            ensure(coef is not None and coef.shape == (len(CAPS), 2, b - a))
        else:
            ensure(coef is None)
        self.model = (
            np.ascontiguousarray(coef, dtype=np.float64) if coef is not None else np.empty(0)
        )
        ensure(np.isfinite(self.model).all() and first in (0, 1, 2) and np.isfinite(gap))
        self.index = book.index
        self.read = reader(book, method)
        self.rule = extension("glimpse_decide").rule
        self.first = first
        self.gap = gap

    def add(self, text, level):
        return self.rule(self.read.step(keys(self.index, text)), self.model, level)

    def serve(self, text, task):
        self.read.begin()
        if task == "full":
            addr, gap = self.add(text, 4)
            return addr, gap, 4, len(text), self.read.charges()[2]
        if task == "short":
            b = cut(text, 0, 0)
            addr, gap = self.add(text[:b], 0)
            return addr, gap, 0, b, self.read.charges()[2]
        ensure(task == "adaptive")
        a = b = 0
        for j in range(len(CAPS)):
            b = cut(text, j, b)
            done = b == len(text)
            if not done and j < self.first:
                continue
            addr, gap = self.add(text[a:b], j)
            if done or (self.gap >= 0.0 and gap >= self.gap):
                return addr, gap, j, b, self.read.charges()[2]
            a = b
        raise RuntimeError("The final prefix must be terminal")
