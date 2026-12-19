"""Features for a single question's sections and the ordered pairs it can traverse."""

import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .corroborate import stem
from .fable import check
from .story_signals import STOP

TOKEN = re.compile(r"[^\W_]+")
START = (
    "who",
    "what",
    "when",
    "where",
    "why",
    "how",
    "which",
    "did",
    "was",
    "would",
    "do",
    "is",
    "could",
    "will",
)
CUES = (
    "after",
    "before",
    "then",
    "because",
    "why",
    "think",
    "feel",
    "happen",
    "next",
    "last",
    "first",
    "end",
    "finally",
    "know",
    "want",
    "say",
    "many",
    "not",
    "what",
    "would",
    "all",
    "both",
    "story",
    "more",
    "different",
)
SIGNS = ('"', "'", "!", "?", ",", ".", ":", ";", "\n")
LEXICAL = ("bm25", "cover", "match", "span", "tfidf", "phrase")
NEURAL = ("bge", "late", "rare", "minimum", "sharp", "gap", "contextual", "eq_cos", "other", "vote")


def tokens(s):
    return [t.lower() for t in TOKEN.findall(s)]


def grams(seq):
    return list(zip(seq, seq[1:], strict=False))


def scale(x):
    return np.divide(x, np.maximum(1e-8, np.linalg.norm(x, axis=1, keepdims=True)))


@dataclass
class Panel:
    words: np.ndarray
    raw: dict
    local: np.ndarray
    edge: np.ndarray
    shared: np.ndarray
    source: np.ndarray

    @property
    def shape(self):
        return self.local.shape[:2]

    def examples(self, requests, left, right):
        check(len(requests) == len(left) == len(right) > 0)
        q, n = self.shape
        check(
            np.all((left >= 0) & (left < right) & (right < n))
            and np.all((requests >= 0) & (requests < q))
        )
        v = self.edge[requests, left]
        w = self.edge[requests, right]
        a = self.shared[requests, left, right]
        b = self.source[left, right]
        distance = np.column_stack(
            [right - left, right == left + 1, left / (n - 1), right / (n - 1), n - right]
        )
        return np.column_stack([w, v, w - v, w * v, a, b, distance]).astype("f")


def frequency(keys, index):
    mat = np.zeros((len(keys), len(index)), dtype="f")
    for j, row in enumerate(keys):
        for k, v in Counter(row).items():
            if k in index:
                mat[j, index[k]] = v
    return mat


def overlaps(book):
    n = len(book.sections)
    q = len(book.queries)
    check(n >= 2 and q > 0)
    words = np.array([len(t.split()) for t in book.sections], dtype="i")
    check(words.min() > 0)
    index = {}
    text = []
    for s in book.sections:
        terms = [stem(w) for w in tokens(s)]
        text.append(terms)
        for word in terms:
            index.setdefault(word, len(index))
    check(index)
    queries = [tokens(q) for q in book.queries]
    query = [[stem(w) for w in v] for v in queries]
    d = frequency(text, index)
    h = frequency(query, index)
    seen = (d > 0).astype("f")
    present = (h > 0).astype("f")
    length = d.sum(axis=1)
    size = words / words.mean()
    rarity = np.log((n + 1) / (seen.sum(0) + 0.5))
    content = np.array([k not in STOP and len(k) > 1 for k in index], dtype="f")
    mass = rarity * content
    count = h @ seen.T
    ok = present @ seen.T
    sizeq = np.maximum(1.0, np.array([len(s) for s in query]))[:, None]

    def norm(m):
        return np.maximum((m * present).sum(1, keepdims=True), 1.0e-7)

    tf = 2.2 * d / (d + 1.2 * (0.25 + 0.75 * length[:, None] / max(0.1, float(length.mean()))))
    bm = (h * rarity) @ tf.T
    details = dict(
        bm25=bm,
        content=(h * mass) @ tf.T,
        cover=(present * rarity) @ seen.T / norm(rarity),
        match=(present * mass) @ seen.T / norm(mass),
        span=(present * content) @ d.T,
        share=count / sizeq,
        raw=count,
        unique=ok,
        total=h @ d.T,
        types=present @ d.T,
        length_norm=count / np.sqrt(size),
        tfidf=scale(h * rarity) @ scale(d * rarity).T,
        caps=scale(h * mass) @ scale(d * mass).T,
        text_cos=scale(present * mass) @ scale(seen * mass).T,
    )
    pairs = [grams(r) for r in text]
    slot = {k: j for j, k in enumerate(dict.fromkeys(w for row in pairs for w in row))}
    if slot:
        pd = frequency(pairs, slot)
        pq = frequency([grams(q) for q in query], slot)
        details["phrase"] = pq @ (pd > 0).astype("f").T
        details["pair_count"] = pq @ pd.T
    else:
        details["phrase"] = np.zeros((q, n))
        details["pair_count"] = np.zeros((q, n))
    # Work with just a query's own words when comparing two candidate passages.
    joint = np.zeros((q, n, n, 4), dtype="f")
    s0 = np.zeros((q, n, 7), dtype="f")
    for r, seq in enumerate(query):
        ids = [index[w] for w in seq if w in index]
        if not ids:
            continue
        hit = seen[:, ids]
        w = rarity[ids]
        w = w / w.sum()
        covered = hit @ w
        both = (hit * w) @ hit.T
        joint[r, :, :, 0] = both
        joint[r, :, :, 1] = covered[None, :] - both
        joint[r, :, :, 2] = covered[None, :] + covered[:, None] - both
        joint[r, :, :, 3] = hit @ hit.T
        s0[r, :, 0] = hit[:, 0]
        s0[r, :, 1] = hit[:, -1]
        s0[r, :, 2] = (hit * w).max(1)
        s0[r, :, 3] = covered
        s0[r, :, 4] = hit @ np.arange(1, len(ids) + 1) / len(ids)
        s0[r, :, 5] = (d[:, ids] * w).max(1)
        s0[r, :, 6] = (hit * mass[ids]).max(1)
    sem = scale(d * rarity)
    source = np.stack([sem @ sem.T, (seen * mass) @ seen.T, seen @ seen.T], axis=-1)
    section = np.column_stack(
        [
            words,
            size,
            length,
            seen.sum(1),
            length / np.maximum(words, 1),
            np.arange(n),
            np.arange(n)[::-1],
            np.arange(n) / (n - 1),
            source[:, :, 0].mean(1),
            source[:, :, 1].mean(1),
            *[[t.count(c) for t in book.sections] for c in SIGNS],
            *[
                [(key in z) for z in text]
                for key in (
                    "said",
                    "answer",
                    "therefore",
                    "becaus",
                    "not",
                    "but",
                    "then",
                    "ask",
                    "when",
                )
            ],
        ]
    )
    question = np.array(
        [
            [
                len(x),
                len(set(x)),
                sum(w not in STOP for w in x),
                sum(w in index for w in y),
                *(int(bool(x) and x[0] == z) for z in START),
                *(int(stem(z) in y) for z in CUES),
            ]
            for x, y in zip(queries, query, strict=True)
        ],
        dtype="f",
    )
    base = np.concatenate(
        [
            s0,
            np.broadcast_to(section, (q, *section.shape)),
            np.broadcast_to(question[:, None, :], (q, n, question.shape[-1])),
        ],
        axis=2,
    ).astype("f")
    return words, details, base, joint, source


def ranks(y):
    # Source order breaks scoring ties. No request interacts with another.
    return np.argsort(np.argsort(-y, axis=1, kind="stable"), axis=1, kind="stable")


def assemble(lexical, neural):
    words, detail, base, joint, source = lexical
    q, n = base.shape[:2]
    all_scores = {**detail, **neural}
    keys = [*LEXICAL, *(k for k in (*NEURAL, "joint") if k in neural)]
    features = [base]
    edge = [base[:, :, :7]]
    for name, value in all_scores.items():
        y = np.asarray(value, dtype=float)
        check(y.shape == (q, n) and np.isfinite(y).all())
        if name not in keys:
            features.append(y[:, :, None])
            continue
        r = ranks(y)
        best = np.maximum(y.max(axis=1, keepdims=True), -1e9)
        s = np.maximum(y.std(1, keepdims=True), 1e-6)
        center = np.median(y, axis=1, keepdims=True)
        left = np.pad(y, ((0, 0), (1, 0)), mode="edge")[:, :-1]
        right = np.pad(y, ((0, 0), (0, 1)), mode="edge")[:, 1:]
        gap = y - best
        z = (y - center) / s
        block = np.stack(
            [
                y,
                r,
                gap,
                z,
                y - center,
                left,
                right,
                left - y,
                right - y,
                np.maximum(left, right) - best,
                np.broadcast_to(best, y.shape),
                np.broadcast_to(s, y.shape),
            ],
            axis=-1,
        )
        features.append(block)
        if name in ("bm25", "match", "cover", "tfidf", "phrase", "bge", "late", "sharp", "joint"):
            edge.append(block[:, :, :4])
    raw = {k: all_scores[k] for k in ("bm25", "bge", "late", "joint") if k in all_scores}
    if len(raw) > 1:
        raw["rrf"] = sum(1 / (61 + ranks(v)) for v in raw.values())
    x = np.concatenate(features, axis=2, dtype="f")
    link = np.concatenate(edge, axis=2, dtype="f")
    check(np.isfinite(x).all() and np.isfinite(link).all())
    return Panel(words, raw, x, link, joint, source)
