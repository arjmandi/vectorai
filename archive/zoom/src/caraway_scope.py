"""Immutable page-level sentence boundaries and reversible word closures."""

import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .azalea_scope import Guard, ends, marker
from .caraway import BASE
from .guten import check
from .tulip import digest
from .tulip_grade import OUTSIDE

EXCLUDE = re.compile(
    r"\b(?:exclude[sd]?|excluding|exclusion|non|denial|negative|absen[ct]e?|lack(?:s|ed|ing)?|disallow(?:ed|s)?|unlike|unable|nevertheless|negligible|except(?:ion|ing)?|omit(?:s|ted)?|prohibition|refusal|nevermore|incorrect|ineligible|inability|irrespective|unavailable)\b",
    re.I,
)
END, ORIGINAL, WIDE, CUT = 1, 2, 4, 8
APOSTR = {"'", "’", "‘", "ʼ", "‛", "\x60", "＇"}
APOS_ONLY = {"'t", "’t", "‘t"}
STOPS = {
    "wont",
    "dont",
    "aint",
    "cant",
    "weren",
    "aren",
    "isn",
    "didn",
    "wasn",
    "doesn",
    "n",
    "wouldn",
    "shouldn",
    "hasn",
    "haven",
    "couldn",
    "cannot",
    "couldnt",
    "hasnt",
    "needn",
    "mightn",
}


@lru_cache(maxsize=180000)
def kind(w):
    return (
        int(marker(w)) * ORIGINAL
        | int(bool(OUTSIDE.search(w) or EXCLUDE.search(w) or w.casefold() in STOPS)) * WIDE
    )


@lru_cache(maxsize=150000)
def final(w, u):
    return bool(ends(w, u))


def boundaries(w, ids):
    n = len(w)
    check(n == len(ids))
    bits = np.fromiter(map(kind, w), np.uint8, count=n)
    if n == 0:
        return bits
    bits[-1] |= END
    for i, word in enumerate(w[:-1]):
        nxt = w[i + 1]
        if word[-1] in ".!?…\"»'’”)]}›*_~" and final(word, nxt):
            bits[i] |= END
        if word in APOSTR and i > 0 and nxt.casefold() == "t" and w[i - 1].casefold().endswith("n"):
            bits[i - 1 : i + 2] |= WIDE
        if nxt.casefold() in APOS_ONLY and word.casefold().endswith("n"):
            bits[i : i + 2] |= WIDE
    bits[:-1][np.diff(ids) == 0] |= CUT
    return bits


def path(shard):
    return BASE / (shard + "-scope.npz")


def restore(row):
    f = path(row["shard"])
    check(digest(f) == row["sha"])
    with np.load(f) as z:
        bits = z["bits"]
        ptr = z["ptr"]
    check(ptr[0] == 0 and ptr[-1] == int(row["words"]) == len(bits))
    return [bits[i:j] for i, j in zip(ptr[:-1], ptr[1:], strict=True)]


@dataclass
class Scope:
    bounds: np.ndarray
    cue: np.ndarray
    blocked: np.ndarray
    sentence: np.ndarray
    left: np.ndarray
    right: np.ndarray
    valid: np.ndarray
    edge: np.ndarray

    @classmethod
    def make(cls, bits, policy="wide"):
        check(policy in ("cue", "wide", "sentence"))
        n = len(bits)
        limit = np.r_[0, np.flatnonzero(bits & END) + 1].astype("i")
        check(limit[-1] == n)
        labels = np.repeat(np.arange(len(limit) - 1, dtype="i"), np.diff(limit))
        edge = np.zeros(n + 1, bool)
        edge[limit] = True
        cue = (bits & (ORIGINAL if policy == "cue" else ORIGINAL | WIDE)) != 0
        block = np.logical_or.reduceat(cue, limit[:-1])
        if policy == "sentence":
            block[:] = True
        allow = edge.copy()
        allow[1:] |= ~block[labels]
        allow[1:] &= (bits & CUT) == 0
        check(allow[0] and allow[-1])
        x = np.arange(n + 1, dtype="i")
        a = np.maximum.accumulate(np.where(allow, x, 0))
        b = np.minimum.accumulate(np.where(allow, x, n)[::-1])[::-1]
        check(np.all(a[b] == b) and np.all(b[a] == a))
        return cls(limit, cue, block, labels, a, b, allow, edge)

    def close(self, a, b, all_sentences=False):
        check(0 <= a < b < len(self.left))
        if all_sentences:
            i, j = self.sentence[a], self.sentence[b - 1] + 1
            while not self.valid[self.bounds[i]]:
                i -= 1
            while not self.valid[self.bounds[j]]:
                j += 1
            return int(self.bounds[i]), int(self.bounds[j])
        return int(self.left[a]), int(self.right[b])

    def inspect(self, runs):
        return Guard.inspect(self, runs)
