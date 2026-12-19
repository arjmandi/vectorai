"""Exact expected word F1 decoding for a finite distribution on legal paid intervals."""

from dataclasses import dataclass
from math import lcm

import numpy as np

from .native import extension
from .olive import TESTS
from .rowan import LIMIT, check

READERS = ("forecast", "original", "adapted", "heat", "matched")
BILLS = (-1, 0, 1, 3, 5)
TEMPERATURE = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
BITS = (25, 12, 6)
RULES = ("endpoint", "bag", "position", "word")
MEASURES = ("variation", "peak", "empty", "top_words", *TESTS, "optimum", "ties", "retained")


def menu(n, k=LIMIT):
    check(isinstance(n, int) and 1 <= n <= 384 and isinstance(k, int) and 1 <= k <= LIMIT)
    left, jump = np.nonzero(np.arange(n)[:, None] + np.arange(k) < n)
    return left, left + jump


def rows(sets):
    ptr = [0]
    v = []
    for group in sets:
        v.extend(group)
        ptr.append(len(v))
    check(all(0 <= j < 65536 for j in v))
    return extension("plum").Table(np.array(ptr, "i"), np.array(v, "i"))


def occurrences(text, offsets, first, last, normalize):
    # Wordpiece boundaries can cut a word in two. Normalize the actual quoted slice.
    check(
        isinstance(text, str)
        and offsets.ndim == 2
        and offsets.shape[1] == 2
        and offsets.dtype.kind in "iu"
        and np.all(offsets[:, 0] < offsets[:, 1])
        and np.all(offsets[1:] >= offsets[:-1])
        and offsets[0, 0] >= 0
        and offsets[-1, 1] <= len(text)
    )
    dictionary = {}
    a = offsets[first, 0].tolist()
    b = offsets[last, 1].tolist()
    for i, j in zip(a, b, strict=True):
        count = {}
        group = []
        for word in normalize(text[i:j]):
            m = count.get(word, 0)
            count[word] = m + 1
            group.append(dictionary.setdefault((word, m), len(dictionary)))
        yield group


@dataclass
class Source:
    first: np.ndarray
    last: np.ndarray
    words: object
    positions: object

    @classmethod
    def make(cls, text, offsets, normalize, k=LIMIT, use_words=True, use_positions=True):
        i, j = menu(len(offsets), k)
        words = rows(occurrences(text, offsets, i, j, normalize)) if use_words else None
        positions = (
            rows(range(a, b + 1) for a, b in zip(i.tolist(), j.tolist(), strict=True))
            if use_positions
            else None
        )
        return cls(i, j, words, positions)

    def combine(self, y):
        # Inactive locations and truncation past the model's limit use -inf for both endpoints.
        check(y.dtype == np.float32 and y.ndim == 3 and y.shape[1:] == (self.last[-1] + 1, 2))
        live = np.isfinite(y)
        check(
            np.all(live | np.isneginf(y))
            and live[:, :, 0].any(1).all()
            and np.array_equal(live[:, :, 0], live[:, :, 1])
            and (np.abs(y[live]) < 1000).all()
        )
        return np.ascontiguousarray(y[:, self.first, 0] + y[:, self.last, 1])

    def intervals(self, ids):
        check(ids.dtype.kind in "iu" and ids.min() >= 0 and ids.max() < len(self.first))
        return np.stack((self.first[ids], self.last[ids] + 1), axis=-1).astype(np.int16)

    def sweep(self, y, temperatures=TEMPERATURE, bits=BITS):
        check(self.words is not None and self.positions is not None and len(bits) > 0)
        t = len(temperatures)
        m = len(y)
        v = np.repeat(self.combine(y), t, axis=0)
        p, c = probabilities(v, np.tile(temperatures, m))
        unit = lcm(*range(1, 2 * self.words.limit + 1))
        choices = []
        measures = []
        for depth in bits:
            w = tickets(c, depth)
            result = self.words.read(v, w, 5)
            position = self.positions.read(v, w, 0)
            z = result[:, [0, 1, 1, 2]].copy()
            z[:, 2] = position[:, 2]
            check(np.array_equal(z[:, 0], v.argmax(1)) and np.array_equal(z[:, 0], position[:, 0]))
            check((np.diff(result[:, 6:10].astype(int), axis=1) >= 0).all())
            choices.append(self.intervals(z).reshape(m, t, len(RULES), 2))
            r = result.astype(float)
            mass = 1 << depth
            variation = 0.5 * np.abs(p - w / mass).sum(1)
            live = np.isfinite(v).sum(1)
            check(np.all(variation <= (live - 1) / (2 * mass) + 1e-10))
            optimum = (r[:, 10] * float(1 << 64) + r[:, 11]) / (unit * mass)
            check((optimum + 1e-12 >= r[:, 3] / mass).all() and (optimum <= 1.0 + 1e-12).all())
            info = np.column_stack(
                (variation, r[:, 3:5] / mass, r[:, 5:10], optimum, r[:, 12], live)
            )
            measures.append(info.reshape(m, t, len(MEASURES)))
        return np.stack(choices, axis=2), np.stack(measures, axis=2)


def probabilities(v, temperatures):
    check(
        v.ndim == 2
        and v.dtype == np.float32
        and temperatures.shape == (len(v),)
        and np.isfinite(temperatures).all()
        and np.all(temperatures > 0)
    )
    x = v.astype(np.float64)
    peak = x.max(1, keepdims=True)
    check(np.isfinite(peak).all())
    factor = np.exp((x - peak) / temperatures[:, None])
    cumulative = np.cumsum(factor, axis=1)
    tot = cumulative[:, -1:]
    return factor / tot, cumulative / tot


def tickets(cumulative, depth):
    check(cumulative.ndim == 2 and isinstance(depth, int) and 1 <= depth <= 25)
    mass = 1 << depth
    a = np.rint(cumulative * mass).astype(np.int64)
    w = np.diff(a, axis=1, prepend=np.int64(0))
    check(np.all(w >= 0) and np.all(w.sum(1) == mass))
    return np.ascontiguousarray(w)
