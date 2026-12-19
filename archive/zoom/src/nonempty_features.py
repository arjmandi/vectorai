"""Label-free unary and adjacent features from the original frozen readers."""

from dataclasses import dataclass

import numpy as np

from .obligation import neighbor

SOURCES = {
    "one": ("shared", "lexical"),
    "early": ("early", "lexical"),
    "two": ("shared", "lexical", "reverse"),
    "paid": ("shared", "lexical", "external"),
}


def shape(book):
    n = len(book.keys)
    sizes = np.diff(book.ptr)
    cuts = np.r_[0, np.repeat(sizes, n).cumsum()]
    ids = np.arange(len(book.spans) * n).reshape(-1, n)
    flat = np.concatenate([ids[r].T.ravel() for r in book.rows])
    return cuts, flat


@dataclass
class Feature:
    x: np.ndarray
    k: np.ndarray
    cuts: np.ndarray
    flat: np.ndarray
    topics: int

    def scatter(self, a):
        if len(a) != len(self.flat):
            raise ValueError("Missing predicted rows")
        out = np.empty_like(a)
        out[self.flat] = a
        return out.reshape(-1, self.topics)

    def coordinates(self, docs):
        return np.repeat(docs, self.topics)


def describe(book, scores):
    n = len(book.keys)
    d = np.diff(book.ptr)

    def expanded(p):
        return np.repeat(p, d, axis=0)

    ones = np.ones((len(book.spans), n))
    lengths = np.log1p(book.words)[:, None] * ones
    distance = np.concatenate([(np.arange(k) + 0.5) / k for k in d])[:, None]
    beginning = np.zeros_like(ones)
    beginning[book.ptr[:-1]] = 1.0
    end = np.zeros_like(ones)
    end[book.ptr[1:] - 1] = 1.0
    features = [
        lengths,
        book.cues[:, None] * ones,
        distance * ones,
        beginning,
        end,
        expanded(np.log1p(d))[:, None] * ones,
    ]
    ranks = []
    top = []
    for name, x in scores.items():
        s = np.asarray(x.score, float)
        if s.shape != ones.shape or not np.isfinite(s).all():
            raise ValueError("Invalid input shape")
        peak = np.maximum.reduceat(s, book.ptr[:-1], axis=0)
        second = np.stack(
            [np.partition(s[r], -min(len(s[r]), 2), axis=0)[-min(len(s[r]), 2)] for r in book.rows]
        )
        u = s - expanded(peak)
        weight = np.exp(u)
        soft = weight / expanded(np.add.reduceat(weight, book.ptr[:-1], axis=0))
        rank = np.concatenate(
            [np.argsort(np.argsort(-s[r], axis=0, kind="stable"), axis=0) for r in book.rows]
        )
        last, following = neighbor(s, book.ptr)
        t = np.log1p(rank)
        winner = rank == 0
        features.extend(
            [
                s,
                np.maximum(s, 0),
                t,
                winner,
                expanded(peak),
                expanded(second),
                u,
                last,
                following,
                np.maximum(last, following),
                s.max(1, keepdims=True) * ones,
                s - s.mean(1, keepdims=True),
                soft,
            ]
        )
        ranks.append(t)
        top.append(s)
        if name in ("shared", "early", "reverse"):
            features.extend(
                [
                    x.no,
                    x.yes,
                    x.polarity,
                    x.positive,
                    abs(x.polarity),
                    x.edge,
                    x.early,
                    s - x.early,
                    np.maximum(x.early, 0),
                    np.minimum(s, x.early),
                    x.early * s,
                ]
            )
        else:
            features.extend([expanded(x.mention), expanded(x.sign)])
    if len(top) > 1:
        for a, b in ((top[0], top[1]), (ranks[0], ranks[1])):
            features.extend([np.minimum(a, b), np.maximum(a, b), abs(a - b)])

    def prev(x):
        y = np.roll(x, 1, axis=0)
        y[book.ptr[:-1]] = 0.0
        return y

    first = next(iter(scores.values()))
    s = top[0]
    similarity = np.exp(-0.5 * abs(s - prev(s)))
    support = 1 / (1 + np.exp(-np.clip(np.minimum(s, prev(s)), -30.0, 30.0)))
    k = [
        ones,
        np.clip(first.edge, 0, 8) / 8,
        similarity,
        support,
        book.cues[:, None] * ones,
        (book.words[:, None] <= 12) * ones,
    ]
    cuts, flat = shape(book)
    # Construct one statement chain at a time for contiguous native passes.
    x = np.stack(features, axis=2).reshape(len(flat), -1)[flat]
    x = np.hstack([x, np.eye(n)[flat % n]])
    strengths = np.stack(k, axis=2).reshape(len(flat), -1)[flat]
    strengths[cuts[:-1], 1:] = 0
    return Feature(x, strengths, cuts, flat, n)
