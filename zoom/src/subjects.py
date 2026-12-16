"""A dictionary written before seeing any question. No annotation input."""

import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.special import expit, softmax

from .story_signals import STOP

TOKEN = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*", re.UNICODE)
DEPTH = (1, 2, 4, 8, 16, 32, 64, 128, 512)
LIMIT = 320
CHOICES = ("names", "recurring", "shared")
SEED = 4247


def norm(text):
    return " ".join(text.replace("’", "'").casefold().split())


def frequency(docs):
    total = Counter()
    caps = Counter()
    inner = Counter()
    for doc in docs:
        token = list(TOKEN.finditer(doc))
        for j, word in enumerate(token):
            value = word.group()
            key = value.casefold()
            up = value[0].isupper()
            if len(key) > 1:
                total[key] += 1
                caps[key] += int(up)
                inner[key] += int(up and j > 0)
            if not up:
                continue
            for k in (2, 3):
                if j + k > len(token):
                    continue
                last = token[j + k - 1]
                if not last.group()[0].isupper():
                    continue
                phrase = doc[word.start() : last.end()]
                if len(phrase) > 48 or any(not (c.isalpha() or c in " .-'’") for c in phrase):
                    continue
                phrase = norm(phrase)
                total[phrase] += 1
                caps[phrase] += 1
                inner[phrase] += int(j > 0)
    return total, caps, inner


def matches(docs, terms):
    """Literal matches can overlap. No match may cross a paragraph delimiter."""
    source = [norm(t) for t in docs]
    span = "\n".join(source)
    offsets = np.cumsum([len(x) + 1 for x in source])
    exact = np.zeros((len(terms), len(source)), bool)
    loose = np.zeros_like(exact)
    for j, key in enumerate(terms):
        hit = []
        whole = []
        start = 0
        while True:
            i = span.find(key, start)
            if i < 0:
                break
            end = i + len(key)
            hit.append(i)
            if (i == 0 or not span[i - 1].isalnum()) and (
                end == len(span) or not span[end].isalnum()
            ):
                whole.append(i)
            start = i + 1
        if hit:
            loose[j, np.searchsorted(offsets, hit, side="right")] = True
        if whole:
            exact[j, np.searchsorted(offsets, whole, side="right")] = True
    return exact, loose


def lexicon(docs, limit=LIMIT):
    total, capital, inside = frequency(docs)

    def score(w):
        n = total[w]
        return n + 3 * capital[w] + 6 * inside[w]

    singles = [
        w
        for w, n in total.items()
        if " " not in w and n >= 2 and (w not in STOP or inside[w] > 0.33 * n)
    ]
    phrases = [
        w for w, n in total.items() if " " in w and n >= 2 and w.split()[-1].strip(".") not in STOP
    ]
    single = sorted(singles, key=lambda w: (-score(w), w))
    pair = sorted(phrases, key=lambda w: (-score(w), w))
    content = sorted(singles, key=lambda w: (-total[w], w))
    # Fixed allocation, then deduplicate and fill vacant entries.
    keys = list(dict.fromkeys([*single[:112], *pair[:80], *content[:128], *single, *pair]))[:limit]
    return keys, total, capital, inside


def term_features(question, keys):
    q = norm(question)
    token = Counter(w.casefold() for w in TOKEN.findall(question))
    result = []
    for w in keys:
        pieces = TOKEN.findall(w)
        matches = [token[t] for t in pieces]
        start = q.find(w)
        result.append(
            (
                q.count(w),
                int(start >= 0),
                int(any(matches)),
                min(matches),
                max(matches),
                sum(matches),
                np.mean(np.asarray(matches) > 0),
                start / max(1, len(q)),
                len(q),
                len(token),
                len(q.split()),
            )
        )
    return np.array(result, "f")


def facts(a, df, n, s):
    count = a.sum(1)
    f = np.maximum(1e-8, df / n)
    v = [count, count / (df + 0.5), count / np.sqrt(df + 0.5)]
    for h in DEPTH:
        hits = a[:, :h].sum(1)
        v.extend(
            (
                hits,
                (hits - h * f) / np.sqrt(0.5 + h * f * (1 - f)),
                np.log((hits + 0.5) / (h * f + 0.5)),
            )
        )
    pos = np.partition(np.where(a[:, :64], np.arange(64), 64), 3, axis=1)[:, :4]
    pos.sort(axis=1)
    first = np.where(a.any(1), a.argmax(1), a.shape[1])
    v.extend(
        (
            first,
            s[np.minimum(first, len(s) - 1)],
            np.full(len(df), s[0]),
            np.full(len(df), s[0] - s[1]),
            np.full(len(df), s[7]),
        )
    )
    for p in (expit(s), softmax(0.5 * s), softmax(s)):
        c = a @ p
        d = a @ (p * p)
        v.extend([c, c / (f + 0.002), c * c - d, d, np.full(len(df), p.sum())])
    return np.column_stack((*v, pos))


@dataclass
class Vocabulary:
    terms: list
    exact: np.ndarray
    loose: np.ndarray
    stats: np.ndarray
    counts: np.ndarray

    @classmethod
    def write(cls, docs, limit=LIMIT):
        if not docs or any(not d.strip() for d in docs):
            raise ValueError("Check book source")
        keys, total, capital, inside = lexicon(docs, limit)
        if not keys:
            raise ValueError("No recurring terms")
        exact, loose = matches(docs, keys)
        n = len(docs)
        counts = np.stack([m.sum(1) for m in (exact, loose)])
        lengths = np.array([len(t.split()) for t in docs])
        stats = []
        for i, k in enumerate(keys):
            c = total[k]
            df, sub = counts[:, i]
            row = [
                c,
                c / n,
                capital[k] / c,
                inside[k] / c,
                capital[k],
                inside[k],
                len(k),
                len(k.split()),
                bool(set(k.split()) & STOP),
                df,
                sub,
                df / n,
                sub / n,
                (df + 1) / (sub + 1),
                c / (df + 1),
            ]
            for a in exact[i], loose[i]:
                index = np.flatnonzero(a)
                if len(index):
                    mass = np.bincount(index * 12 // n, minlength=12) / len(index)
                    cost = lengths[index]
                    row.extend(
                        [
                            index.std() / n,
                            (index[-1] - index[0]) / n,
                            (mass * mass).sum(),
                            np.count_nonzero(mass),
                            cost.mean(),
                            np.median(cost),
                        ]
                    )
                else:
                    row.extend([0.0] * 6)
            stats.append(row)
        return cls(keys, exact, loose, np.array(stats, "f"), counts)

    def inputs(self, question, ids, s):
        if (
            ids.shape != (512,)
            or s.shape != ids.shape
            or not np.isfinite(s).all()
            or np.min(ids) < 0
            or np.max(ids) >= self.exact.shape[1]
            or len(np.unique(ids)) != len(ids)
        ):
            raise ValueError("Check first-stage predictions")
        x = term_features(question, self.terms)
        u = np.column_stack([self.stats, x])
        ix = np.argsort(-s, kind="stable")
        rank = ids[ix]
        columns = [
            facts(np.ascontiguousarray(m[:, rank]), f, m.shape[1], s[ix].astype("d"))
            for m, f in zip((self.exact, self.loose), self.counts, strict=True)
        ]
        result = np.column_stack((u, *columns)).astype("f")
        if not np.isfinite(result).all():
            raise ArithmeticError("Invalid features")
        return result, u.shape[1]


def draw(a, b, seed):
    if a.shape != b.shape or a.ndim != 2 or a.dtype != bool or b.dtype != bool or a.shape[1] <= 80:
        raise ValueError("Check matched samples")
    required = a | b
    required[:, :32] = True
    keep = required.copy()
    rng = np.random.default_rng(seed)
    for row in keep:
        row[rng.choice(np.arange(32, len(row)), 48, replace=False)] = True
    i, j = np.nonzero(keep)
    w = np.where(required[i, j], 1.0, (a.shape[1] - 32) / 48)
    return i, j, w
