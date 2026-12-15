"""Choose source intervals at several thresholds of a fixed mutual-maximum rule."""

import json
from ctypes import c_float
from dataclasses import dataclass

import torch

LEVELS = tuple(k / 8.0 for k in range(8, -9, -1))
PANEL = (("strict", 1.0), ("center", 0.0), ("wide", -1.0))


def offsets(context, pairs, table):
    """Match the published trim, retaining the source location of an empty response."""
    result = []
    for i, j in pairs:
        if not 0 <= i <= j < len(table):
            raise ValueError("Invalid pair")
        a, b = table[i][0], table[j][1]
        if not 0 <= a <= b <= len(context):
            raise ValueError("Invalid offsets")
        raw = context[a:b]
        text = raw.strip()
        start = a + len(raw) - len(raw.lstrip())
        stop = start + len(text)
        if context[start:stop] != text:
            raise ArithmeticError("Unrecoverable sentence")
        result.append((start, stop))
    return tuple(result)


def serialize(text, addresses):
    return json.dumps(
        [(a, b, text[a:b]) for a, b in addresses],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode()


def direct(context, r, fn, z, delta):
    pairs = fn.decode(z[2], z[-1] + delta, r.n)
    return serialize(context, offsets(context, pairs, r.offsets))


@dataclass(frozen=True)
class Menu:
    entries: tuple
    cutoff: float

    @classmethod
    def from_scores(cls, context, r, fn, z):
        x, threshold = z[2:]
        if threshold.dtype != torch.float32 or x.dtype != torch.float32:
            raise ValueError("Binary32 required")
        pairs = fn.decode(x, threshold - 1.0, r.n)
        locations = offsets(context, pairs, r.offsets)
        tuples = tuple(
            (float(x[i, j - i if fn.thin else j]), address)
            for (i, j), address in zip(pairs, locations, strict=True)
        )
        return cls(tuples, float(threshold))

    def get(self, cut):
        if not -1 <= cut <= 1:
            raise ValueError("Insufficient menu")
        # Each addition and comparison matches the binary32 threshold in the reader.
        threshold = c_float(self.cutoff + c_float(cut).value).value
        return tuple(address for value, address in self.entries if value > threshold)
