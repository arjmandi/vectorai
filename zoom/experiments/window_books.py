"""Shared word codes and addresses. Keep answers outside every timed algorithm."""

import csv
import time
from dataclasses import dataclass

import numpy as np

from reports.books import DEMO, WORKS, source
from src.overview import STOP
from src.window_flow import ids

from .volume_data import full

BOOKS = ("alice", "glass", "oz", "wild")
TEST = tuple(range(24, 44))
SCALE = tuple(range(44, 48))
NATURAL = (*range(4), *TEST)
SIZE = 1 << 20
LIMITS = (128, 512, 1024, 4096)
MODES = ("all", "content")


def norm(w):
    s = w.lower()
    i, j = 0, len(s)
    while i < j and not s[i].isalnum():
        i += 1
    while j > i and not s[j - 1].isalnum():
        j -= 1
    return s[i:j]


@dataclass
class Source:
    id: int
    text: np.ndarray
    queries: list
    topics: list
    boundaries: np.ndarray
    vocab: int
    load: float
    words: float

    def questions(self, mode):
        if mode not in MODES:
            raise ValueError("Check question condition")
        return [q[mode] for q in self.queries]


def artificial(j):
    t = time.perf_counter()
    if j == 44:
        text = np.arange(SIZE, dtype=np.int32) % 8
        target = text[31::-1].copy()
    elif j == 45:
        rng = np.random.default_rng(24911)
        text = rng.integers(0, 65536, SIZE, dtype=np.int32)
        target = text[rng.integers(0, SIZE, size=32)].copy()
    elif j in (46, 47):
        b = inputs(0)
        text = np.resize(b.text, SIZE)
        target = (
            b.questions("all")[0]
            if j == 46
            else np.arange(b.vocab + 10, b.vocab + 42, dtype=np.int32)
        )
    else:
        raise ValueError("Synthetic input")
    return Source(
        j,
        text,
        [dict(all=target)],
        ["scale"],
        ids([0, SIZE]),
        int(text.max()) + 1,
        time.perf_counter() - t,
        0.0,
    )


def inputs(j):
    if j in SCALE:
        return artificial(j)
    t = time.perf_counter()
    if 0 <= j < len(BOOKS):
        key = BOOKS[j]
        docs = source(key)[0].split("\n\n")
        with open(DEMO / "questions.tsv") as f:
            q = [r["question"] for r in csv.DictReader(f, delimiter="\t") if r["book"] == key]
        topics = ["demo"] * len(q) + ["preset"] * len(WORKS[key][2])
        q.extend(WORKS[key][2])
    elif j in TEST:
        published = full(j)
        docs = published["docs"]
        q = published["questions"]
        topics = ["books"] * len(q)
    else:
        raise ValueError("Check book number")
    u = time.perf_counter()
    book = {"": 0}
    samples = [a.split() for a in docs]
    boundaries = ids(np.r_[0, np.cumsum(list(map(len, samples)))])
    text = ids([book.setdefault(norm(w), len(book)) for para in samples for w in para])
    questions = []
    for v in q:
        x = list(filter(bool, map(norm, v.split())))
        questions.append(
            dict(
                all=ids([book.get(w, len(book)) for w in x]),
                content=ids([book.get(w, len(book)) for w in x if w not in STOP]),
            )
        )
    if len(text) != boundaries[-1] or not min(np.diff(boundaries)) > 0 or len(text) < 8192:
        raise ArithmeticError("Invalid book coordinates")
    return Source(j, text, questions, topics, boundaries, len(book), u - t, time.perf_counter() - u)


def batches(n, g):
    for name, lmin, lmax in (("short", 32, 512), ("long", 512, 8192)):
        seen = {}
        while len(seen) < 16384:
            size = g.integers(lmin, lmax + 1, size=16384)
            start = g.integers(0, n + 1 - size)
            for x, y in zip(start.tolist(), (start + size).tolist(), strict=True):
                seen[(x, y)] = None
                if len(seen) == 16384:
                    break
        yield name, ids(list(seen), 2)
