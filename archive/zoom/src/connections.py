"""Infer a possible topic from one request and its source. No annotations at inference."""

import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.special import softmax

from .story_signals import STOP

TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


def words(s):
    return [v for v in TOKEN.findall(s) if len(v) > 1 and v.casefold() not in STOP]


def ratings(s, exponent=1.0):
    return softmax(np.asarray(s, dtype="d") * exponent)


def feedback(x):
    """First four elementary symmetric statistics. Vectorized in the term dimension."""
    sums = x.sum(1)
    squares = (x * x).sum(1)
    cubes = (x**3).sum(1)
    fourth = (x**4).sum(1)
    pair = (sums * sums - squares) * 0.5
    triple = (sums * pair - sums * squares + cubes) / 3
    quad = (sums * triple - pair * squares + sums * cubes - fourth) / 4
    return np.maximum(np.column_stack([sums, pair, triple, quad]), 0)


@dataclass
class Dictionary:
    index: dict
    count: sparse.csr_matrix
    stats: np.ndarray
    df: np.ndarray

    @classmethod
    def build(cls, docs):
        if not len(docs):
            raise ValueError("Empty book")
        vocab = {}
        token = []
        ptr = [0]
        tf = []
        capitals = Counter()
        for p in docs:
            local = Counter()
            for word in words(p):
                term = word.casefold()
                key = vocab.setdefault(term, len(vocab))
                local[key] += 1
                capitals[key] += int(word[0].isupper())
            for key, amount in local.items():
                token.append(key)
                tf.append(amount)
            ptr.append(len(token))
        tok = np.array(token, dtype=int)
        count = sparse.csr_matrix((np.array(tf, "f"), tok, ptr), shape=(len(docs), len(vocab)))
        count.sort_indices()
        df = np.bincount(tok, minlength=len(vocab))
        total = np.bincount(tok, tf, minlength=len(vocab))
        peak = np.zeros(len(vocab))
        np.maximum.at(peak, tok, tf)
        info = np.column_stack(
            [
                df,
                df / len(docs),
                total,
                total / max(1, sum(tf)),
                total / df,
                peak,
                peak / total,
                np.array([capitals[i] for i in range(len(df))]) / total,
                list(map(len, vocab)),
                [w.isdigit() for w in vocab],
            ]
        ).astype("f")
        return cls(vocab, count, info, df)

    def inputs(self, question, ranking, quality):
        """One row per hypothesized term. Only high-ranked source passages enter the query features."""
        if len(set(ranking)) != len(ranking) or len(ranking) == 0:
            raise ValueError("Expect distinct candidates")
        p = self.count[ranking]
        items = np.unique(p.indices)
        active = items[self.df[items] >= 2]
        if not len(active):
            return active, None
        counts = p[:, active].T.toarray()
        match = (counts > 0).astype("f")
        local = Counter(
            self.index[w.casefold()] for w in words(question) if w.casefold() in self.index
        )
        query = np.array([local[k] for k in active], "f")
        positions = np.where(match > 0, np.arange(len(ranking)), len(ranking))
        first = np.sort(positions, axis=1)[:, :4]
        features = [self.stats[active], query, first, counts.sum(1), counts.max(1)]
        for size in (1, 3, 5, 8, 16, 32):
            num = match[:, :size].sum(1)
            features.extend([num, num / self.df[active], num / np.sqrt(self.df[active])])
        for k, raw in enumerate(quality):
            v = raw[ranking].astype("f")
            centered = (v - v.mean()) / max(float(v.std()), 1.0e-5)
            sorted_val = np.sort(np.where(match > 0, centered, -10.0), axis=1)[:, ::-1]
            features.append(sorted_val[:, :3])
            # Evidence contributed by 1, 2, 3 or 4 distinct candidates.
            weights = ratings(centered, 1.0).astype("f")
            stats = feedback(match * weights[None, :])
            features.extend([stats, stats[:, 0] / np.maximum(1, self.df[active])])
            if not k:
                features.extend(
                    [
                        feedback(match * ratings(centered, 0.5)[None, :]),
                        (np.log1p(counts) * weights[None, :]).sum(1),
                    ]
                )
        a = np.column_stack(features).astype("f")
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite topic signals")
        return active, a

    def assign(self, active, scores, raw, keep=32):
        """Convert topic scores into independent document features and a compressed incidence."""
        n = self.count.shape[0]
        if len(active) == 0:
            return np.zeros((n, 19), "f"), np.empty(0, int), np.empty(0, "f")
        if len(scores) != len(active) or not np.isfinite(scores).all():
            raise ValueError("Invalid topic logits")
        base = np.argsort(-scores, kind="stable")[:keep]
        keys = active[base]
        weight = scores[base].astype("f")
        # No document count or sequence ID in the probability prediction.
        mat = self.count[:, keys].toarray()
        match = (mat > 0).astype("f")
        idf = np.log((n + 1) / (self.df[keys] + 0.5))
        freq = self.df[keys] / n
        best = np.where(match > 0, weight, -25.0).max(1)
        features = [
            best,
            best - weight[0],
            match[:, 0],
            match[:, :3].sum(1),
            match[:, :8].sum(1),
            match.sum(1),
            mat[:, 0],
            np.broadcast_to(weight[0], n),
            np.broadcast_to(freq[0], n),
        ]
        for exponent in (0.5, 1.0):
            p = ratings(weight, exponent).astype("f")
            features.extend(
                [
                    (match * p).sum(1),
                    (mat * p).sum(1),
                    (match * (p * idf)).sum(1),
                    (match * (p / np.sqrt(freq))).sum(1),
                ]
            )
        # Untrained terms and conventional pseudo-relevance feedback.
        simple = raw[:, 11] if raw.shape[1] > 11 else np.zeros(len(active))
        alternative = self.count[:, active]
        features.extend([alternative @ ratings(-0.25 * simple), alternative @ ratings(-simple)])
        return np.column_stack(features).astype("f"), keys, weight
