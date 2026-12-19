"""A novel index for locating an omitted passage in a critical discussion.

Candidate construction sees the novel sentences and the left and right sides of
the discussion. Neither an expected answer length nor an answer location is an input.
"""

import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.ndimage import maximum_filter1d

from .index import terms
from .waves import HALFLIFE, WEIGHTS, trace

COMMON = frozenset(
    """a about above after again against all also am an and any are as at be because been before being below between both but by can cannot could did do does doing down during each either even few for from further had has have having he her here herself him himself his how i if in into is it its itself just may me might more most must my myself no nor not of off on once only or other our ours ourselves out over own same shall she should so some such than that the their theirs them themselves then there these they this those through to too under until up us very was we were what when where which while who whom why will with would you your yours yourself yourselves whose yet much another never ever nothing now like would should time these say said man men one two chapter novel latter book narrative narrator author character text reader story passage scene page novel p pp s t ll d ve re m""".split()
)
QUOTED = re.compile(r'[“"]([^"”]{3,170})[”"]')
DIALOG = re.compile(r"[\"“”‘’]")
NAME = re.compile(r"\b[A-Z][a-z]+\b")


def stem(s):
    if len(s) > 4 and s.endswith("ies"):
        return s[:-3] + "y"
    for k in ("ing", "ed", "s"):
        if len(s) > len(k) + 3 and s.endswith(k) and not s.endswith("ss"):
            return s[: -len(k)]
    return s


def grams(words):
    for w in words:
        yield w
        if w not in COMMON and len(w) > 2:
            yield "~" + stem(w)
    for a, b in zip(words, words[1:], strict=False):
        if a not in COMMON or b not in COMMON:
            yield a + " " + b
    for a, b, c in zip(words, words[1:], words[2:], strict=False):
        if a not in COMMON or b not in COMMON or c not in COMMON:
            yield a + " " + b + " " + c


def window(x, r):
    if r < 0:
        raise ValueError("Invalid radius")
    a = np.pad(x, ((0, 0), (r + 1, r))).cumsum(1, dtype="d")
    return (a[:, 2 * r + 1 :] - a[:, : -2 * r - 1]).astype("f")


def neighbors(x, ids, shift):
    y = ids + shift
    return np.where(
        (y >= 0) & (y < x.shape[1]), np.take_along_axis(x, y.clip(0, x.shape[1] - 1), axis=1), 0.0
    )


def rank(x, k):
    # A stable full sort is used for reproducible shortlist diagnostics.
    return np.argsort(-x, axis=1, kind="stable")[:, :k]


def quote(anchor, width, n):
    if not (1 <= width <= n and 0 <= anchor < n):
        raise ValueError("Invalid source coordinates")
    start = min(n - width, max(0, int(anchor) - width // 2))
    return start, start + width


@dataclass
class Features:
    ids: np.ndarray
    x: np.ndarray
    ordinary: int
    control: np.ndarray
    events: tuple


CONTROLS = (
    "sentence",
    "bm25",
    "rare",
    "phrase",
    "unordered",
    "flow",
    "reversed",
    "pool",
    "impulses",
    "raw3",
    "ordered_neighborhood",
)


class Novel:
    def __init__(self, sentences):
        if len(sentences) < 5:
            raise ValueError("Need at least five source sentences")
        self.sentences = sentences
        self.n = len(sentences)
        vocabulary = {}
        indices = []
        values = []
        offsets = [0]
        signal = []
        for sentence in sentences:
            words = terms(sentence)
            for gram, count in Counter(grams(words)).items():
                indices.append(vocabulary.setdefault(gram, len(vocabulary)))
                values.append(count)
            offsets.append(len(indices))
            signal.append(
                [
                    len(words),
                    len(sentence),
                    int(bool(DIALOG.search(sentence))),
                    len(NAME.findall(sentence)),
                    int("?" in sentence),
                    int("!" in sentence),
                ]
            )
        self.attributes = np.asarray(signal, "f")
        self.vocab = vocabulary
        freq = np.bincount(indices, minlength=len(vocabulary))
        self.freq = freq / self.n
        idf = np.log1p((self.n + 0.5 - freq) / (0.5 + freq)).astype("f")
        self.idf = idf
        count = sparse.csr_matrix(
            (values, indices, offsets), shape=(self.n, len(vocabulary)), dtype="f"
        )
        count.sort_indices()
        size = self.attributes[:, 0]
        self.lengths = size
        penalty = 1.2 * (0.25 + 0.75 * size / size.mean().clip(min=1))
        count.data = 2.2 * count.data / (count.data + np.repeat(penalty, np.diff(count.indptr)))
        self.lookup = count.T.tocsr()

    def codes(self, text, reverse):
        words = terms(text)
        mark = {k for group in QUOTED.findall(text) for k in terms(group)}
        weighting = Counter()
        near = Counter()
        for i, w in enumerate(words):
            if w not in COMMON and len(w) > 2:
                distance = i if reverse else len(words) - i - 1
                near[w] += 2.0 ** (-distance / 24.0)
                near["~" + stem(w)] += 2.0 ** (-distance / 24.0)
        for k in grams(words):
            if k in self.vocab:
                weighting[k] += 1
        columns = [[] for _ in range(7)]
        for term, count in weighting.items():
            idx = self.vocab[term]
            stemmed = term.startswith("~")
            length = term.count(" ") + 1
            idf = float(self.idf[idx])
            amount = (1.0 + np.log(count)) * idf
            if length == 1:
                if not stemmed:
                    columns[0].append((idx, idf * count))
                if term in COMMON or len(term) < 3:
                    continue
                val = amount * (0.4 if stemmed else 0.6)
                columns[1].append((idx, val))
                columns[2].append((idx, idf * (0.4 if stemmed else 0.6) * near[term]))
                if self.freq[idx] <= 0.012 or term in mark:
                    columns[3].append((idx, val * (1.0 + (term in mark))))
                if term in mark and not stemmed:
                    columns[6].append((idx, amount))
            else:
                columns[length + 2].append((idx, amount))
        return columns

    def channels(self, pairs):
        data = []
        columns = []
        ptr = [0]
        for left, right in pairs:
            for t, reverse in [(left, False), (right, True)]:
                for bits in self.codes(t, reverse):
                    columns.extend(k for k, _ in bits)
                    data.extend(v for _, v in bits)
                    ptr.append(len(columns))
        q = sparse.csr_matrix(
            (data, columns, ptr), shape=(len(ptr) - 1, len(self.vocab)), dtype="f"
        )
        return (q @ self.lookup).toarray().reshape(len(pairs), 2, 7, self.n)

    def inputs(self, pairs, k=80):
        if not pairs or k < 1 or k > self.n:
            raise ValueError("Invalid inputs")
        eye = self.channels(pairs)
        lft, rgt = eye[:, 0], eye[:, 1]
        z = lft + rgt
        n = len(pairs)
        a = np.arange(n)[:, None]
        # Baselines have no access to the prediction targets.
        first = z[:, 0]
        simple = window(first, 2)
        total_words = window(self.lengths[None], 2)
        simple /= 1.0 + 0.65 * total_words / max(1.0, total_words.mean())
        rare = window(z[:, 3], 2)
        phrase = z[:, 4] + 1.5 * z[:, 5] + 0.8 * z[:, 6]
        local = z[:, 1] + 0.65 * z[:, 2] + 1.2 * z[:, 3] + 2.0 * phrase
        neighborhood = window(local, 2)
        prefix = lft[:, 3] + 0.65 * lft[:, 2] + 2.0 * lft[:, 4] + 2.0 * lft[:, 5]
        suffix = rgt[:, 3] + 0.65 * rgt[:, 2] + 2.0 * rgt[:, 4] + 2.0 * rgt[:, 5]
        # Separate the sparse physical field (used for exact event tests) from the
        # additional, denser lexical features used when fitting the quote reader.
        impulses = eye[:, :, 3] + 2.0 * eye[:, :, 4] + 2.0 * eye[:, :, 5]
        center = impulses.sum(1)
        fields = []
        for h in HALFLIFE:
            fields.append((trace(impulses, h), trace(impulses, h, True)))
        future = sum(w * s[0] for w, s in zip(WEIGHTS, fields, strict=True))
        past = sum(w * s[1] for w, s in zip(WEIGHTS, fields, strict=True))

        def join(f, b):
            return center + f + b + 0.125 * f * b

        directed = join(future[:, 0], past[:, 1])
        reverse = join(future[:, 1], past[:, 0])
        same = join(0.5 * future.sum(1), 0.5 * past.sum(1))
        oriented = trace(prefix, 6.0) + trace(suffix, 6.0, True)
        ballots = [
            first,
            simple,
            rare,
            phrase,
            same,
            directed,
            reverse,
            neighborhood,
            center,
            local,
            oriented,
        ]
        refs = np.stack([q.argmax(1) for q in ballots], axis=1)
        assert refs.shape == (n, len(CONTROLS))
        # Reserve high-ranking places from every method, and locations near those places.
        pooled = np.zeros_like(first)
        select = min(48, k)
        rewards = (1.0 / (4.0 + np.arange(select))).astype("f")[None, :]
        # The candidate pool is common to both learned readers. It does not get
        # oriented signals, or know that the critical discussion has two sides.
        for q in (first, simple, rare, phrase, same, neighborhood, center, local):
            loc = rank(q, select)
            pooled[a, loc] += rewards * (q[a, loc] > 0)
        combined = pooled + 0.5 * window(pooled, 1) + 0.15 * window(pooled, 2)
        ids = rank(combined, k)
        stat = []

        def at(x):
            return x[a, ids]

        def add(*v):
            stat.extend(v)

        def local_stats(x):
            f = at(x)
            add(f, f / np.maximum(1.0, x.max(1, keepdims=True)))

        for x in [first, simple, rare, phrase, same, neighborhood, center, local, pooled, combined]:
            local_stats(x)
        for t in range(z.shape[1]):
            x = z[:, t, :]
            v = at(x)
            add(v)
            for r in [1, 2, 5, 20]:
                area = window(x, r)
                y = at(area)
                add(y, y / np.maximum(1.0, area.max(1, keepdims=True)))
            add(at(maximum_filter1d(x, size=5, axis=1, mode="constant")))
        for f, b in fields:
            q = f.sum(1)
            t = b.sum(1)
            add(at(q + t), at(q * t), at(np.minimum(q, t)))
        add(ids / self.n, ids, np.log1p(self.n - ids))
        for shift in [-2, -1, 0, 1, 2]:
            add(neighbors(local, ids, shift), neighbors(phrase, ids, shift))
            loc = (ids + shift).clip(0, self.n - 1)
            stat.extend(self.attributes[loc].transpose(2, 0, 1))
        boundary = len(stat)
        for x in [directed, reverse, oriented]:
            local_stats(x)
        for x in [lft, rgt]:
            for t in [1, 2, 3, 4, 5, 6]:
                q = x[:, t, :]
                add(at(q), at(window(q, 2)))
        for f, b in fields:
            for left_id, right_id in [(0, 1), (1, 0)]:
                prev = at(f[:, left_id])
                nxt = at(b[:, right_id])
                add(
                    prev,
                    nxt,
                    prev * nxt,
                    np.minimum(prev, nxt),
                    prev - at(impulses[:, left_id]),
                    nxt - at(impulses[:, right_id]),
                )
        for x in [prefix, suffix]:
            for shift in [-3, -2, -1, 0, 1, 2, 3]:
                add(neighbors(x, ids, shift))
        result = np.stack(stat, axis=2).astype("f")
        if not np.isfinite(result).all():
            raise ArithmeticError("Invalid features")
        return Features(ids, result, boundary, refs, (impulses[:, 0], impulses[:, 1], center))
