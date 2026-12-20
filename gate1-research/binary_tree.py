"""Binary context-tree weighting for raw observations, with zero-padded histories."""

import math

from dyadic_price import price
from sign_interval import TOTAL, Interval

HALF = math.log(2)


def loghalf(a, b):
    hi, lo = max(a, b), min(a, b)
    return hi + math.log1p(math.exp(lo - hi)) - HALF


class Node:
    __slots__ = ("one", "count", "kt", "mix")

    def __init__(self):
        self.one = self.count = 0
        self.kt = self.mix = 0.0

    def predict(self):
        return (self.one + 0.5) / (self.count + 1.0)


class Tree:
    def __init__(self, depth):
        if not isinstance(depth, int) or depth < 0 or depth > 32:
            raise ValueError("Invalid history")
        self.depth = depth
        self.nodes = {}
        self.history = 0

    def path(self):
        name = 1
        out = [name]
        for j in range(self.depth):
            name = 2 * name + ((self.history >> j) & 1)
            out.append(name)
        return out

    def predict(self):
        p = 0.5
        for j, name in enumerate(reversed(self.path())):
            node = self.nodes.get(name)
            if node is None:
                p = 0.5
            elif j == 0:
                p = node.predict()
            else:
                w = math.exp(node.kt - node.mix - HALF)
                p = w * node.predict() + (1 - w) * p
        return p

    def integer(self):
        return min(TOTAL - 1, max(1, round(self.predict() * TOTAL)))

    def feed(self, b):
        if b not in (0, 1):
            raise ValueError("Binary input required")
        for j, name in enumerate(reversed(self.path())):
            node = self.nodes.setdefault(name, Node())
            prob = node.predict()
            node.kt += math.log(prob if b else 1 - prob)
            node.count += 1
            node.one += b
            if j:
                left, right = self.nodes.get(2 * name), self.nodes.get(2 * name + 1)
                pair = (left.mix if left else 0.0) + (right.mix if right else 0.0)
                node.mix = loghalf(node.kt, pair)
            else:
                node.mix = node.kt
        self.history = ((self.history << 1) | b) & ((1 << self.depth) - 1)


def encode(data, depth):
    model = Tree(depth)
    arc = Interval(0)
    for byte in data:
        for j in range(8):
            b = (byte >> j) & 1
            arc.observe(model.integer(), b)
            model.feed(b)
    length, k = price(arc)
    return k.to_bytes(length, "big")


def decode(data, depth, size):
    if not 0 <= size <= 4096:
        raise ValueError("Bad size")
    model = Tree(depth)
    arc = Interval(8 * len(data))
    k = int.from_bytes(data, "big")
    buf = bytearray(size)
    for i in range(size):
        for j in range(8):
            b = arc.read(model.integer(), k)
            buf[i] |= b << j
            model.feed(b)
    if not arc.canonical(k) or price(arc)[0] != len(data):
        raise ValueError("Nonminimal grid point")
    return bytes(buf)
