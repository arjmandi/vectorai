"""Conditional predictions on the graph of all edges touching at least one landmark."""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .data import CACHE
from .native import extension
from .rooted_features import cues
from .story_signals import STOP
from .subjects import TOKEN

K = 8
MIN_WORDS = 30
SEED = 87241
DIR = CACHE / "reciprocal"
KINDS = ("marginal", "separate", "linked")
D = 34


def index(docs, qs):
    vocab = {}
    counts, caps = Counter(), Counter()
    freq, ids, ptr = [], [], [0]
    for j, text in enumerate([*docs, *qs]):
        w = Counter()
        for word in TOKEN.findall(text):
            v = word.casefold()
            if v in STOP or len(v) <= 1:
                continue
            if j < len(docs):
                i = vocab.setdefault(v, len(vocab))
                counts[i] += 1
                caps[i] += int(word[0].isupper())
            elif v in vocab:
                i = vocab[v]
            else:
                continue
            w[i] += 1
        ids.extend(w.keys())
        freq.extend(w.values())
        ptr.append(len(ids))
    cap = np.asarray([caps[i] / counts[i] for i in range(len(vocab))], "f")
    return extension("reciprocal").Index(
        np.array(ptr, "i"), np.array(ids, "i"), np.array(freq, "i"), cap, len(docs)
    )


@dataclass
class Edition:
    data: object
    lexical: object
    words: np.ndarray
    eligible: np.ndarray

    @classmethod
    def load(cls, x):
        words = np.array([len(p.split()) for p in x.docs], "i")
        eligible = np.flatnonzero(words >= MIN_WORDS).astype("i")
        if len(eligible) <= K:
            raise ValueError("Too few eligible locations")
        return cls(x, index(x.docs, x.qs), words, eligible)

    def prepare(self, j):
        x = self.data
        a = x.ids[j]
        loc = np.flatnonzero(self.words[a] >= MIN_WORDS)
        count = len(loc)
        if count < K or len(a) != 512:
            raise ValueError("Missing landmarks")
        other = np.ones(len(x.docs), bool)
        other[a] = False
        ids = np.asarray(np.r_[a[loc], self.eligible[other[self.eligible]]], dtype="i")
        if not np.array_equal(np.sort(ids), self.eligible):
            raise ArithmeticError("Incomplete eligible pool")
        n = len(ids)
        r = np.full(n, 513, "f")
        r[:count] = loc + 1
        score = np.full(n, -16.0, "f")
        score[:count] = x.scores[j, loc]
        role = np.zeros((n, 4), "f")
        role[:count] = x.role[j, loc]
        mass = np.exp(score.astype(float) - score[0])
        base = np.column_stack(
            (
                score,
                r,
                r < 513,
                role,
                self.words[ids],
                ids / len(self.words),
                self.lexical.nodes(j, ids),
                mass / mass.sum(),
                np.arange(n) < K,
            )
        ).astype("f")
        q = np.array(
            [
                *cues(x.qs[j]),
                *x.scores[j, [0, 1, 2, 3, 7, 15, 31, 127, 511]],
                *self.words[a[:K]],
                count,
                n,
                x.scores[j].std(),
                mass.sum(),
                mass[:K].sum() / mass.sum(),
            ],
            dtype="f",
        )
        return Question(self, j, ids, count, base, q)


@dataclass
class Question:
    edition: Edition
    number: int
    ids: np.ndarray
    count: int
    local: np.ndarray
    query: np.ndarray

    def marginal(self, idx):
        base = self.local[idx]
        return np.column_stack((base, np.broadcast_to(self.query, (len(base), len(self.query)))))

    def pairs(self, left, right, shared=None):
        if shared is None:
            shared = self.edition.lexical.pairs(self.number, self.ids[left], self.ids[right])
        if shared.shape != (len(left), D):
            raise ValueError("Check pair features")
        return np.column_stack((self.marginal(right), self.local[left], shared))

    def graph(self):
        """One copy per undirected edge in row-major landmark order."""
        n = len(self.ids)
        left, right = edges(n)
        shared = self.edition.lexical.pairs(self.number, self.ids[left], self.ids[right])
        rows = np.column_stack(
            (
                np.r_[self.local[right], self.local[left]],
                np.broadcast_to(self.query, (2 * len(left), len(self.query))),
                np.r_[self.local[left], self.local[right]],
                np.tile(shared, (2, 1)),
            )
        )
        return rows


def edges(n, k=K):
    if n < k or k < 1:
        raise ValueError("Not enough nodes")
    return np.triu_indices(k, k=1, m=n)


def draws(rng, yes, head, k, source=None):
    """Retain the leading sites and every positive, with an unbiased sampled tail."""
    n = len(yes)
    keep = yes.copy()
    keep[:head] = True
    valid = np.ones(n, bool)
    if source is not None:
        valid[source] = False
        if source >= K:
            valid[K:] = False
    tail = np.flatnonzero(valid & ~keep)
    chosen = rng.choice(tail, size=min(k, len(tail)), replace=False)
    keep &= valid
    w = np.zeros(n)
    w[keep] = 1.0
    if len(chosen):
        w[chosen] = len(tail) / len(chosen)
    idx = np.flatnonzero(w)
    if not np.all(w[valid & yes] == 1) or abs(w.sum() - valid.sum()) > 1e-7:
        raise ArithmeticError("Invalid sample weights")
    return idx, w[idx]


def examples(q, target, rng):
    n = len(target)
    hit = np.isin(q.ids, list(target))
    if n != hit.sum() or not 1 <= n <= 4:
        raise ValueError("Missing a marked training address")
    ids, weight = draws(rng, hit, 32, 48)
    nodes = (q.marginal(ids), hit[ids].astype("f"), weight)
    left, right, ws = [], [], []
    for i in np.flatnonzero(hit):
        idx, work = draws(rng, hit, 24, 32, i)
        left.extend([i] * len(idx))
        right.extend(idx)
        ws.extend(work)
    u = np.asarray(left, "i")
    v = np.asarray(right, "i")
    if np.any(u == v) or np.any((u >= K) & (v >= K)):
        raise ArithmeticError("Nonexistent edge")
    links = (q.pairs(u, v), hit[v].astype("f") / max(1, n - 1), np.array(ws))
    return nodes, links
