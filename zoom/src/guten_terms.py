"""Independent lexical controls and a field of location on exact book coordinates."""

import math
import re
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .corroborate import stem
from .guten import WORD, check
from .native import extension

TERM = re.compile(r"[^\W_]+")
STOP = frozenset(
    """
a about after all an and any are as at be been before being but by can could did do does
doing for from had has have having he her herself him himself his how i if in into is it
its itself me my myself no nor of on or our ourselves out over she should so some such than
that the their theirs them themselves then there these they this those through to too under
up us was we were what when where which who whom whose why will with would you your yours
""".split()
)
STRIDES = (96, 16, 4, 0, 1)


def normalize(surface):
    return [stem(t.lower()) for t in TERM.findall(surface)]


def bm25(left, right, length, postings, terms):
    count = len(left)
    score = np.zeros(count)
    penalty = 1.2 * (0.25 + 0.75 * length / max(length.mean(), 1e-8))
    for term in sorted(set(terms)):
        if term not in postings:
            continue
        pos = postings[term]
        tf = pos.searchsorted(right) - pos.searchsorted(left)
        inv = math.log((count + 1) / ((tf > 0).sum() + 0.5))
        score += inv * (2.2 * tf / (tf + penalty))
    return score


@dataclass
class Dictionary:
    postings: dict
    counts: np.ndarray
    right: np.ndarray

    @classmethod
    def build(cls, shelf):
        index = defaultdict(list)
        counts = [0]
        for t in shelf.chunks:
            for word in WORD.finditer(t):
                stems = normalize(word.group())
                for k in stems:
                    index[k].append(len(counts) - 1)
                counts.append(counts[-1] + len(stems))
        check(len(counts) == shelf.n + 1)
        return cls(
            {k: np.asarray(p, "i4") for k, p in index.items()},
            np.asarray(counts, "i4"),
            np.ascontiguousarray(shelf.right, "i4"),
        )

    @property
    def bytes(self):
        return (
            sum(len(k.encode()) + a.nbytes + 4 for k, a in self.postings.items())
            + self.counts.nbytes
            + self.right.nbytes
        )

    def lexical(self, q, shelf):
        terms = normalize(q)

        def run(a, b):
            return bm25(a, b, self.counts[b] - self.counts[a], self.postings, terms)

        return run(shelf.ptr[:-1], shelf.ptr[1:]), run(shelf.lo, shelf.hi)

    def inputs(self, q):
        keys = {stem(t) for raw in TERM.findall(q) if len(t := raw.lower()) >= 2 and t not in STOP}
        weights = []
        addresses = []
        starts = [0]
        for k in sorted(keys):
            if k not in self.postings or len(k) < 2:
                continue
            hits = np.unique(self.postings[k])
            freq = len(np.unique(self.right.searchsorted(hits, side="right")))
            weights.append(math.sqrt(math.log((len(self.right) + 1) / (freq + 0.5))))
            addresses.append(hits)
            starts.append(starts[-1] + len(hits))
        return (
            self.right,
            np.asarray(starts, "i4"),
            np.concatenate(addresses) if addresses else np.array([], "i4"),
            np.asarray(weights, "d"),
        )


def solve(info, stride=0):
    return extension("guten").peaks(*info, stride)
