"""Lossless location vectors. Only the literal source and shared code lengths enter decoding."""

import heapq
import re
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from functools import cached_property, lru_cache

from .fact_compact import Alphabet

START = re.compile(r"(?<![^\W_])[^\W_]")
END = re.compile(r"[^\W_](?![^\W_])")
KINDS = ("raw", "axis", "mixed", "unique", "gamma", "word")
SPACE = {"row": 8, "first": 48, "more": 48, "length": 16}


def assign(weights):
    """Minimum expected integer prefix length for this finite positive histogram."""
    if len(weights) < 2 or min(weights) <= 0:
        raise ValueError("Invalid counts")
    heap = [(w, (i,)) for i, w in enumerate(weights)]
    heapq.heapify(heap)
    n = [0] * len(heap)
    while len(heap) > 1:
        a, u = heapq.heappop(heap)
        b, v = heapq.heappop(heap)
        for i in u + v:
            n[i] += 1
        heapq.heappush(heap, (a + b, u + v))
    return n


class Bits:
    def __init__(self):
        self.v = self.n = 0

    def add(self, x, n):
        if not 0 <= x < (1 << n):
            raise ValueError("Check symbol width")
        self.v = (self.v << n) | x
        self.n += n

    def gamma(self, x):
        if x < 0:
            raise ValueError("Negative integer")
        self.add(x + 1, (x + 1).bit_length() * 2 - 1)

    def blob(self):
        pad = -self.n % 8
        return (self.v << pad).to_bytes((self.n + pad) // 8, "big")


class Reader:
    def __init__(self, data):
        self.v = int.from_bytes(data, "big")
        self.n = len(data) * 8

    def read(self, n):
        if not 0 <= n <= self.n:
            raise ValueError("Premature end of location")
        self.n -= n
        return self.v >> self.n & ((1 << n) - 1)

    def gamma(self):
        n = 0
        while not self.read(1):
            n += 1
            if n > 63:
                raise ValueError("Integer too large")
        return (1 << n) + self.read(n) - 1

    def check(self):
        if self.n >= 8 or self.read(self.n):
            raise ValueError("Nonzero padding or extra data")


class Code:
    """Canonical code, smallest symbol first within each group of equal lengths."""

    def __init__(self, lengths):
        if len(lengths) < 2 or min(lengths) < 1 or max(lengths) > 63:
            raise ValueError("Invalid code size")
        cells = sorted((n, i) for i, n in enumerate(lengths))
        self.enc = [None] * len(lengths)
        self.dec = []
        prev = rank = 0
        for n, i in cells:
            rank <<= n - prev
            if rank >= 1 << n:
                raise ValueError("Code oversubscribed")
            self.enc[i] = (rank, n)
            if n != prev:
                self.dec.append((n - prev, {}))
            self.dec[-1][1][rank] = i
            rank += 1
            prev = n
        if rank != 1 << prev:
            raise ValueError("Incomplete tree")

    def get(self, source):
        v = 0
        for width, words in self.dec:
            v = v << width | source.read(width)
            if v in words:
                return words[v]
        raise ValueError("Unknown code")


def widths(k):
    if not 1 <= k <= 128:
        raise ValueError("Check role count")
    return {**SPACE, **{i: i + 2 for i in range(k)}}


def symbols(lengths, k):
    counts = widths(k)
    if len(lengths) != sum(counts.values()):
        raise ValueError("Unexpected table length")
    codes = {}
    i = 0
    for label, width in counts.items():
        codes[label] = Code(lengths[i : i + width])
        i += width
    return codes


@dataclass
class Lexeme:
    s: str

    @cached_property
    def starts(self):
        important, ordinary = [], []
        for m in START.finditer(self.s):
            i = m.start()
            (important if self.s[i].isupper() or self.s[i].isdigit() else ordinary).append(i)
        return important + ordinary

    @cached_property
    def lookup(self):
        return {x: j for j, x in enumerate(self.starts)}

    @cached_property
    def ends(self):
        return [m.end() for m in END.finditer(self.s)]


def events(lines, values):
    memory = {}

    @lru_cache(maxsize=128)
    def line(i):
        if not 0 <= i < len(lines):
            raise ValueError("Bad line number")
        return Lexeme(lines[i])

    for i, value in enumerate(values):
        if value is None:
            yield i, i + 1, None
        elif value in memory:
            yield i, memory[value], None
        else:
            yield i, i, None
            memory[value] = i
            j, x, y = value
            text = line(j)
            if not 0 <= x < y <= len(text.s):
                raise ValueError("Bad span")
            part = "first" if j == 0 else "more"
            yield "row", min(j, SPACE["row"] - 1), j if j >= SPACE["row"] - 1 else None
            rank = text.lookup.get(x, SPACE[part])
            if rank >= SPACE[part] - 1:
                yield part, SPACE[part] - 1, x
            else:
                yield part, rank, None
            last = bisect_right(text.ends, y)
            length = last - 1 - bisect_right(text.ends, x)
            if last and text.ends[last - 1] == y and 0 <= length < SPACE["length"] - 1:
                yield "length", length, None
            else:
                yield "length", SPACE["length"] - 1, y - x - 1


def fit(records, k):
    hist = Counter()
    for doc in records:
        if len(doc.addresses) != k:
            raise ValueError("Incompatible inputs")
        hist.update((name, v) for name, v, _ in events(doc.lines, doc.addresses))
    return bytes(
        n
        for label, size in widths(k).items()
        for n in assign([hist[label, i] + 1 for i in range(size)])
    )


def compress(lines, values, codes):
    bits = Bits()
    for name, v, extra in events(lines, values):
        if codes:
            bits.add(*codes[name].enc[v])
        else:
            bits.gamma(v)
        if extra is not None:
            bits.gamma(extra)
    return bits.blob()


def expand(lines, blob, k, codes):
    bits = Reader(blob)

    def get(label):
        return codes[label].get(bits) if codes else bits.gamma()

    @lru_cache(maxsize=128)
    def line(i):
        if not 0 <= i < len(lines):
            raise ValueError("No matching sentence")
        return Lexeme(lines[i])

    result = []
    for i in range(k):
        n = get(i)
        if n == i + 1:
            result.append(None)
        elif n < i:
            result.append(result[n])
        elif n == i:
            loc = get("row")
            j = bits.gamma() if loc == SPACE["row"] - 1 else loc
            text = line(j)
            part = "first" if j == 0 else "more"
            start = get(part)
            if start == SPACE[part] - 1:
                x = bits.gamma()
            elif start < len(text.starts):
                x = text.starts[start]
            else:
                raise ValueError("No matching word")
            length = get("length")
            if length == SPACE["length"] - 1:
                y = x + 1 + bits.gamma()
            else:
                e = bisect_right(text.ends, x) + length
                if e >= len(text.ends):
                    raise ValueError("No matching endpoint")
                y = text.ends[e]
            if not 0 <= x < y <= len(text.s):
                raise ValueError("Address outside line")
            result.append((j, x, y))
        else:
            raise ValueError("Invalid index")
    bits.check()
    return tuple(result)


class Codec:
    def __init__(self, mode, k, model=b""):
        if mode not in KINDS or not 1 <= k <= 128:
            raise ValueError("Unsupported format")
        self.mode = mode
        self.k = k
        self.model = model
        if mode != "word" and model:
            raise ValueError("Unnecessary model")
        self.codes = symbols(model, k) if mode == "word" else {}

    def encode(self, doc):
        values = doc.addresses
        if len(values) != self.k:
            raise ValueError("Inconsistent role count")
        if self.mode in ("word", "gamma"):
            return compress(doc.lines, values, self.codes)
        a = Alphabet(doc.lines)
        if self.mode == "unique":
            index = dict.fromkeys(values)
            u = len(index)
            bits = Bits()
            bits.add(u - 1, (self.k - 1).bit_length())
            for i, v in enumerate(index):
                index[v] = i
                bits.add(a.rank(*v) if v else 0, (a.base - 1).bit_length())
            for v in values:
                bits.add(index[v], (u - 1).bit_length())
            return bits.blob()
        raw = []
        for v in values:
            if v is None:
                raw.append(0)
            else:
                j, x, y = v
                a.rank(j, x, y)
                if j >= 65535 or y >= (1 << 24):
                    raise ValueError("Raw address outside domain")
                raw.append(((j + 1) << 48) | (x << 24) | y)
        return a.encode(self.mode, raw)

    def decode(self, doc, blob):
        if self.mode in ("word", "gamma"):
            return expand(doc.lines, blob, self.k, self.codes)
        a = Alphabet(doc.lines)
        if self.mode == "unique":
            bits = Reader(blob)
            u = 1 + bits.read((self.k - 1).bit_length())
            if u > self.k:
                raise ValueError("Invalid number of unique entries")
            values = [a.unrank(bits.read((a.base - 1).bit_length())) for _ in range(u)]
            indices = [bits.read((u - 1).bit_length()) for _ in range(self.k)]
            if max(indices) >= u:
                raise ValueError("Missing address")
            bits.check()
            return tuple(values[i] for i in indices)
        return a.decode(self.mode, blob, self.k)
