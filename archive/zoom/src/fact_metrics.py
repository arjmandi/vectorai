"""Scoring only. Use v1.1 aliases only here, after generating all predictions."""

import re
import string
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from .two_sentences import metric

DROP = str.maketrans("", "", string.punctuation)
ARTICLES = re.compile(r"\b(?:a|an|the)\b")
FIXED = {"yes", "no", "noanswer"}


@lru_cache(maxsize=131072)
def plain(s):
    return " ".join(s.lower().translate(DROP).split())


@lru_cache(maxsize=131072)
def answer(s):
    return " ".join(ARTICLES.sub(" ", s.lower().translate(DROP)).split())


def harmonic(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


def grade(x, y):
    # The official code gives EM for two empty, normalized answers but no token F1.
    same = int(x == y)
    if not same and (x in FIXED or y in FIXED):
        return 0, 0.0, 0.0, 0.0
    a, b = x.split(), y.split()
    hits = (Counter(a) & Counter(b)).total()
    if not hits:
        return same, 0.0, 0.0, 0.0
    p, r = hits / len(a), hits / len(b)
    return same, harmonic(p, r), p, r


def matching(edges):
    """Match predicted triples to distinct compatible references."""
    partner = {}

    def augment(i, seen):
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in partner or augment(partner[j], seen):
                partner[j] = i
                return True
        return False

    return sum(augment(i, set()) for i in range(len(edges)))


def links(hits, n, k):
    p = hits / n if n else 0.0
    r = hits / k if k else 0.0
    return int(hits == n == k), harmonic(p, r), p, r


def put(row, key, v):
    for name, value in zip(("em", "f1", "prec", "recall"), v, strict=True):
        row[key + name] = value


@dataclass(frozen=True)
class Rubric:
    primary: str
    alternatives: tuple
    targets: tuple
    key: frozenset

    @classmethod
    def load(cls, raw, aliases):
        expected = answer(raw["answer"])
        alt = set(answer(x) for x in aliases.get(raw["answer_id"], ()))
        alt.discard(expected)
        triples = raw["evidences"]
        ids = raw["evidences_id"] or [(None, None, None)] * len(triples)
        items = []
        for (t, r, v), (src, label, dst) in zip(triples, ids, strict=True):
            if label is not None and label != r:
                raise ValueError("Unaligned evidence IDs")
            subject = {plain(t), *(plain(x) for x in aliases.get(src, ()))}
            value = {plain(v), *(plain(x) for x in aliases.get(dst, ()))}
            items.append((subject, plain(r), value))
        return cls(
            expected,
            tuple(sorted(alt)),
            tuple(items),
            frozenset((t, int(j)) for t, j in raw["supporting_facts"]),
        )

    def words(self, text):
        x = answer(text)
        one = grade(x, self.primary)
        options = [one] + [grade(x, y) for y in self.alternatives]
        return one, tuple(map(max, zip(*options, strict=True)))

    def triples(self, statements):
        got = {tuple(map(plain, item)) for item in statements}
        edges = [
            tuple(j for j, (sx, y, vx) in enumerate(self.targets) if s in sx and y == r and v in vx)
            for s, r, v in sorted(got)
        ]
        total = sum(bool(row) for row in edges)
        return links(total, len(got), len(self.targets)), links(
            matching(edges), len(got), len(self.targets)
        )

    def scores(self, text, support, statements):
        strict, word = self.words(text)
        evidence, distinct = self.triples(statements)
        sp = metric(support, self.key)
        pe = word[2] * sp[2] * evidence[2]
        re_ = word[3] * sp[3] * evidence[3]
        joint = word[0] * sp[0] * evidence[0], harmonic(pe, re_), pe, re_
        result = {}
        for prefix, values in (
            ("", word),
            ("sp_", sp),
            ("evi_", evidence),
            ("joint_", joint),
            ("literal_", strict),
            ("distinct_", distinct),
        ):
            put(result, prefix, values)
        return result
