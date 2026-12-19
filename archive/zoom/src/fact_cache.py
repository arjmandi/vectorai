"""Demand-driven exact phrase views on a machine that retains the immutable text."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .fact_codec import RELATIONS, encode
from .fact_spans import evaluate
from .native import extension

CODES = {r: i for i, r in enumerate(RELATIONS)}
U24 = (1 << 24) - 1


def decode(token, lines):
    v = int(token)
    if not v:
        return None
    j = (v >> 48) - 1
    x = (v >> 24) & U24
    y = v & U24
    if not 0 <= j < len(lines) or not 0 <= x < y <= len(lines[j]):
        raise ValueError("Invalid cached coordinates")
    return j, x, y, lines[j][x:y]


def codes(raw, axes, requested, width=30):
    return extension("fact_write").peaks(raw, *axes, requested, width)


def batches(sources, capacity, maximum):
    if capacity <= 0 or maximum <= 0:
        raise ValueError("Invalid writer batch size")
    ordered = sorted(range(len(sources)), key=lambda i: -len(sources[i].ids))
    i = 0
    while i < len(ordered):
        size = max(1, min(maximum, capacity // len(sources[ordered[i]].ids)))
        yield ordered[i : i + size]
        i += size


def dense(sources, indices, full=True):
    n = len(sources[indices[0]].ids)
    base = (("ids", 0), ("shape", 0))
    extras = (("line", -1), ("left", 0), ("right", 0)) if full else ()
    values = []
    for field, pad in base + extras:
        x = np.full((len(indices), n), pad, dtype=getattr(sources[indices[0]], field).dtype)
        for j, i in enumerate(indices):
            s = getattr(sources[i], field)
            x[j, : len(s)] = s
        values.append(x)
    return values


@dataclass
class Work:
    requested: int = 0
    writes: int = 0
    tokens: int = 0
    padded: int = 0
    fields: int = 0
    skipped: int = 0
    encoded: int = 0
    batches: int = 0
    tokenization: float = 0.0
    compute: float = 0.0
    store: float = 0.0


class Library:
    """Source reads below have no access to the question, task mask or correct article."""

    def __init__(self, predict, mode, capacity=4096, maximum=96, tokenizer=None):
        if mode not in ("fresh", "pair", "source", "raw", "batch"):
            raise ValueError("Check retention rule")
        self.predict = predict
        self.mode = mode
        self.capacity = capacity
        self.maximum = maximum
        self.tokenizer = tokenizer
        self.work = Work()
        self.index = {}

    @property
    def whole(self):
        return self.mode in ("source", "raw", "batch")

    def get(self, h, role):
        if self.mode not in ("raw", "batch"):
            raise ValueError("Peak-only code cannot replay all logits")
        c, v = self.index[h]
        return c, v[:, CODES[role], :]

    def read(self, h, role, count, width=30, temperature=1.0):
        c, v = self.get(h, role)
        return c, evaluate(v, c.line, count, width, temperature)

    def index_key(self, a, n):
        if self.mode == "fresh":
            return n
        if self.mode == "pair":
            return a.h, CODES[a.role]
        return a.h

    def write(self, parts):
        work = self.work
        work.requested += len(parts)
        if self.mode in ("fresh", "batch"):
            self.index.clear()
        needed = {}
        keys = []
        for i, a in enumerate(parts):
            k = self.index_key(a, i)
            keys.append(k)
            if k not in self.index and k not in needed:
                needed[k] = a
        work.skipped += len(parts) - len(needed)
        if not needed:
            return keys
        places = tuple(needed)
        articles = tuple(needed.values())
        work.writes += len(places)
        w0 = perf_counter()
        sections = [encode(a.name, a.lines, tok=self.tokenizer) for a in articles]
        work.tokenization += perf_counter() - w0
        complete = self.mode in ("raw", "batch")
        work.tokens += sum(len(s.ids) for s in sections)
        for group in batches(sections, self.capacity, self.maximum):
            u = perf_counter()
            ids, flags, *axes = dense(sections, group, not complete)
            work.padded += ids.size
            work.batches += 1
            v = perf_counter()
            computed = self.predict(ids, flags)
            if computed.dtype != np.float32 or computed.shape != (*ids.shape, len(RELATIONS), 2):
                raise ValueError("Expected complete article fields")
            w = perf_counter()
            work.compute += w - v
            if complete:
                for j, i in enumerate(group):
                    source = sections[i]
                    raw = computed[j, : len(source.ids)].copy()
                    self.index[places[i]] = (source, raw)
                    work.encoded += raw.nbytes + sum(a.nbytes for a in vars(source).values())
                    work.fields += len(RELATIONS)
            else:
                roles = (
                    np.empty((len(group), 0), "i")
                    if self.whole
                    else np.array([[CODES[articles[i].role]] for i in group], "i")
                )
                packed = codes(computed, axes, roles)
                work.encoded += packed.nbytes
                work.fields += packed.size
                for j, i in enumerate(group):
                    self.index[places[i]] = packed[j]
            work.store += (perf_counter() - w) + (v - u)
        return keys

    def quote(self, parts):
        if self.mode in ("raw", "batch"):
            raise ValueError("Choose a peak retention rule")
        keys = self.write(parts)
        out = []
        for k, part in zip(keys, parts, strict=True):
            values = self.index[k]
            code = values[CODES[part.role] if self.whole else 0]
            out.append(decode(code, part.lines))
        return out
