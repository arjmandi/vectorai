"""Existing compact attention, frozen velocity tables and the original passage address."""

import hashlib
from dataclasses import dataclass

import numpy as np

from .data import CACHE
from .tangent import Memory

BOOKS = (24, 27, 32, 41)
NODES = (2, 3, 5, 9, 17, 33, 65, 129, 513, 4097, 65537)
SIZES = (256, 32)
SOURCES = ("fixed_ordinary256", "fixed_slope256", "direct256", "field256")
CONTROLS = ("q", "hidden", "v")
DRAWS = tuple(f"{k}{r}" for r in NODES for k in ("draw", "grid"))
SOLVERS = ("direct", *DRAWS)
WRITE = ("direct", "draw33")
HOME = CACHE / "response_audit"
CAP = 32.0
BINS = 8193


def check(ok, *message):
    if not ok:
        raise ValueError(message or "Invalid numerical or address input")


def stamp(arrays):
    h = hashlib.sha256()
    for k in sorted(arrays):
        x = np.ascontiguousarray(arrays[k])
        check(not x.dtype.hasobject)
        h.update(str((k, x.dtype.str, x.shape)).encode())
        h.update(x.tobytes())
    return h.hexdigest()


def table_set(table):
    check(set(table) == set(DRAWS) | {"rotation"})
    for key in DRAWS:
        row = table[key]
        check(row.shape == (BINS,) and row.dtype == np.float64 and np.isfinite(row).all())
        check((row >= 0).all() and (row <= 1).all() and row[0] > 0)
    a = table["rotation"]
    check(a.shape == (384, 384) and a.dtype == np.float32)
    check(float(np.max(abs(a.astype("d") @ a.astype("d").T - np.eye(384)))) < 1e-6)


def probability(gap, table=None):
    if table is None:
        w = np.exp(-gap)
    else:
        loc = np.minimum(gap, CAP) * ((BINS - 1) / CAP)
        ix = np.minimum(loc.astype(np.int32), BINS - 2)
        dx = loc - ix
        w = table[ix] * (1 - dx) + table[ix + 1] * dx
    return w / w.sum(axis=1, keepdims=True)


def validate(memory):
    check(len(memory) == 12)
    for m in memory:
        check(isinstance(m, Memory) and m.k.shape == m.v.shape == SIZES and m.b.shape == (256,))
        check(all(x.dtype == np.float16 and np.isfinite(x).all() for x in (m.k, m.v, m.b)))


def normalized(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def pool(x, ptr):
    check(x.ndim == 2 and x.shape[1] == 384 and ptr.ndim == 1 and ptr.dtype.kind in "iu")
    check(ptr[0] == 0 and ptr[-1] == len(x) and np.all(np.diff(ptr) > 0))
    return np.add.reduceat(x, ptr[:-1], axis=0, dtype="d") / np.diff(ptr)[:, None]


def address(pooled, rotation):
    x = (normalized(pooled) @ rotation).astype("f")
    values = (np.clip(np.rint(x * 48), -7, 7) + 7).astype(np.uint8)
    return values[:, ::2] | (values[:, 1::2] << 4)


def decode(code):
    check(code.ndim == 2 and code.shape[1] == 192 and code.dtype == np.uint8)
    x = np.stack((code & 15, code >> 4), axis=2).reshape(len(code), 384)
    check(np.max(x) <= 14)
    return (x.astype("f") - 7) / 48


def lookup_score(question, code, rotation):
    return normalized(question) @ rotation @ normalized(decode(code)).T


def unrounded(question, paragraph, centered):
    if centered:
        center = paragraph.mean(0)
        return normalized(question - center) @ normalized(paragraph - center).T
    return normalized(question) @ normalized(paragraph).T


@dataclass(frozen=True)
class Result:
    means: dict
    sums: dict
    tag: str
    cells: int
    high: int
    largest: float


def responses(q, ptr, heads, tables, methods, block=256):
    """Fixed key/value coefficients. Only a query and a shared table enter each read."""
    validate(heads)
    check(q.shape == (ptr[-1], 384) and np.isfinite(q).all() and block > 0)
    check(
        methods[0] == "direct"
        and len(set(methods)) == len(methods)
        and set(methods) <= set(SOLVERS)
    )
    out = {m: np.empty((len(ptr) - 1, 384), dtype="d") for m in methods}
    sums = {m: np.zeros(4, dtype="d") for m in methods}
    high, maximum, cells = 0, 0.0, 0
    for h, mem in enumerate(heads):
        sl = slice(h * 32, h * 32 + 32)
        query = np.ascontiguousarray(q[:, sl], dtype="d")
        k, b, v = [u.astype("d") for u in (mem.k, mem.b, mem.v)]
        channels = {m: np.empty((len(q), 32), dtype="d") for m in methods}
        for i in range(0, len(q), block):
            where = slice(i, i + block)
            logits = (query[where] @ k.T) * (1 / np.sqrt(32.0)) + b
            gap = logits.max(axis=1, keepdims=True) - logits
            maximum = max(maximum, float(gap.max()))
            high += int((gap > CAP).sum())
            cells += gap.size
            for name in methods:
                w = probability(gap, None if name == "direct" else tables[name])
                y = w @ v
                channels[name][where] = y
                if name == "direct":
                    y0, w0 = y, w
                    energy = np.sum(y0 * y0)
                sums[name] += np.array(
                    [
                        energy,
                        np.sum((y - y0) ** 2),
                        np.sum(np.abs(w - w0)) * 0.5,
                        np.sum((w - w0) ** 2),
                    ]
                )
        for name, result in channels.items():
            out[name][:, sl] = np.add.reduceat(result, ptr[:-1], axis=0) / np.diff(ptr)[:, None]
        del channels
    check(cells == len(q) * 12 * 256 and all(np.isfinite(v).all() for v in out.values()))
    return Result(out, sums, stamp(out), cells, high, maximum)
