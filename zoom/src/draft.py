"""Convert draft suggestions to credits on literal positions with no target access."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from rapidfuzz.distance import LCSseq

from .accounts import WORDS
from .native import extension


@dataclass
class Alignment:
    log_z: float
    occurrences: int
    scores: np.ndarray


def links(terms, target, weight=4.0, adjacent=10.0, repeat=0.5):
    """Credit match count, word presence, consecutive matching boundary and mention.

    Each source word contains zero or more normalized terms. Holding weights fixed,
    the site and adjacency credits are derivatives of log partition. Presence
    counts paths where this is the first paired term in its source word.
    """
    if not (
        weight > 0
        and adjacent >= 1
        and repeat >= 0
        and np.isfinite([weight, adjacent, repeat]).all()
    ):
        raise ValueError("Invalid affinity or repetition penalty")
    src = [s for row in terms for s in row]
    ids = {}

    def codes(t):
        return np.fromiter((ids.setdefault(s, len(ids)) for s in t), dtype="i4")

    x, y = codes(src), codes(target)
    frequency = np.bincount(x, minlength=len(ids))
    count = np.bincount(y, minlength=len(ids))
    owner = np.repeat(np.arange(len(terms), dtype="i4"), [len(g) for g in terms])
    unary = np.log(weight) - repeat * np.log(frequency[x])
    join = np.full(max(len(x) - 1, 0), np.log(adjacent))
    log_z, mass, cells = extension("draft").marginals(x, y, owner, unary, join)
    if len(x):
        mass[:-1, 2] *= np.diff(owner) == 1
    signals = np.column_stack([mass, (count[x] > 0).astype(float)])
    out = np.zeros((len(terms), 4))
    np.add.at(out, owner, signals)
    if not np.isfinite(out).all() or (out[:, 1:3] > 1 + 1.0e-7).any():
        raise ArithmeticError("Unstable alignment")
    return Alignment(log_z, cells, out)


def bag(terms, target):
    """Simple overlap without access to target order except for adjacent bigrams."""
    seen = set(target)
    pairs = set(zip(target, target[1:], strict=False))
    h = np.array([sum(w in seen for w in row) for row in terms], float)
    g = np.zeros(len(h))
    for k, (a, b) in enumerate(zip(terms, terms[1:], strict=False)):
        if a and b and (a[-1], b[0]) in pairs:
            g[k] = 1
    return np.column_stack([h, h > 0, g, h])


def unordered(terms, target):
    """Uniform matching within each term class with at most one hit per occurrence."""
    total = Counter(s for row in terms for s in row)
    goal = Counter(target)
    prob = {k: min(1.0, goal[k] / v) for k, v in total.items()}
    out = bag(terms, target)
    for i, group in enumerate(terms):
        out[i, 0] = sum(prob[s] for s in group)
        nothing = 1.0
        for term, k in Counter(group).items():
            for j in range(k):
                nothing *= max(0.0, 1.0 - goal[term] / (total[term] - j))
        out[i, 1] = 1.0 - nothing
    out[:, 2] = 0
    return out


def longest(terms, target):
    """Average two deterministic tie resolutions of an ordinary longest subsequence."""
    seq = [w for row in terms for w in row]
    group = np.repeat(np.arange(len(terms), dtype=int), [len(row) for row in terms])
    out = bag(terms, target)
    out[:, :3] = 0.0
    for sign in (1, -1):
        chosen = np.full(len(seq), -1)
        for tag, i, j, k, end in LCSseq.opcodes(seq[::sign], target[::sign]):
            if tag == "equal":
                chosen[i:j] = np.arange(k, end)
        if sign == -1:
            chosen = chosen[::-1]
            chosen[chosen >= 0] = len(target) - 1 - chosen[chosen >= 0]
        used = chosen >= 0
        counts = np.bincount(group[used], minlength=len(terms))
        adj = used[:-1] & used[1:] & (np.diff(chosen) == 1) & (np.diff(group) == 1)
        out[:, 0] += counts * 0.5
        out[:, 1] += (counts > 0) * 0.5
        out[:, 2] += np.bincount(group[:-1][adj], minlength=len(terms)) * 0.5
    return out


def normalize(text):
    return [WORDS.findall(w.lower()) for w in text.split()]


def rewards(terms, target, mode):
    if mode == "overlap":
        return bag(terms, target)
    if mode == "counts":
        return unordered(terms, target)
    if mode == "longest":
        return longest(terms, target)
    if mode == "loose":
        return links(terms, target, weight=22.0, adjacent=1.0).scores
    if mode == "chain":
        return links(terms, target).scores
    if mode == "exact_run":
        return links(terms, target, weight=1.0, adjacent=64.0, repeat=1.0).scores
    raise ValueError("Unknown draft alignment method")
