"""Estimate which sentence addresses matter given a candidate pair of titles."""

import html
import math
import re
from collections import Counter

import numpy as np
from rapidfuzz.distance import LCSseq

from .bridges import STOP, TAG, WORD, ngrams, norm, overlaps, terms


class Text:
    def __init__(self, s):
        s = html.unescape(s)
        self.w = terms(s)
        self.all = set(self.w)
        self.use = self.all - STOP
        self.title = {norm(t) for t in WORD.findall(s) if t[0].isupper()} - STOP
        self.number = {t for t in self.all if any(c.isdigit() for c in t)}
        self.big = ngrams(self.w, 2)
        self.tri = ngrams(self.w, 3)
        self.s = " " + " ".join(self.w) + " "
        self.count = len(s.split())
        self.paren = int("(" in s)
        self.date = int(bool(re.search(r"\b(1[0-9]{3}|20[0-9][0-9])\b", s)))
        self.article = int(
            bool(self.w)
            and self.w[0]
            in {
                "he",
                "his",
                "its",
                "she",
                "her",
                "it",
                "they",
                "this",
                "there",
                "in",
                "the",
                "their",
            }
        )


def cues(a, b):
    return [
        *overlaps(a.use, b.use),
        *overlaps(a.all, b.all),
        len(a.big & b.big),
        len(a.tri & b.tri),
        len(a.title & b.title),
        len(a.number & b.number),
        float(a.s in b.s),
    ]


def compile_pool(question, titles, sentences):
    q = Text(question)
    tt = [Text(TAG.sub("", t)) for t in titles]
    sents = [[Text(s) for s in page] for page in sentences]
    flat = [s for page in sents for s in page]
    body = [Text(" ".join(t)) for t in sentences]
    freq = Counter(w for row in flat for w in row.all)
    mean = max(1.0, np.mean([len(s.w) for s in flat]))
    weight = {w: math.log((len(flat) + 1) / (freq[w] + 0.5)) for w in q.all}
    cue = [
        *map(
            float,
            (
                " " + w + " " in q.s
                for w in [
                    "who",
                    "when",
                    "where",
                    "which",
                    "what",
                    "how",
                    "name",
                    "year",
                    "born",
                    "more",
                    "both",
                    "same",
                    "or",
                    "first",
                    "directed",
                    "written",
                    "county",
                    "number",
                    "country",
                    "older",
                    "earlier",
                ]
            ),
        )
    ]
    base = []
    lexical = []
    for i, group in enumerate(sents):
        rows = []
        t = tt[i]
        for j, s in enumerate(group):
            shared = q.all & s.all
            count = Counter(s.w)
            lexical_score = sum(
                weight[w] * count[w] * 2.2 / (count[w] + 1.2 * (0.25 + 0.75 * len(s.w) / mean))
                for w in sorted(shared)
            )
            common = s.use & q.use
            extra = q.use - t.use
            a = [
                lexical_score,
                j,
                j == 0,
                j == 1,
                len(group),
                len(group) - j,
                j / len(group),
                len(s.w),
                len(t.w),
                len(q.w),
                len(q.use),
                len(s.title),
                len(s.number),
                s.date,
                s.article,
                s.paren,
                len(s.use),
                *cue,
                *cues(q, s),
                *cues(t, s),
                *cues(t, q),
                *overlaps(extra, s.use),
                len(q.title & s.title - t.use),
                len(common - t.use),
                len(s.title - t.use - q.use),
                sum(weight[w] for w in sorted(common - t.use)),
                sum(weight[w] for w in sorted(common)),
                LCSseq.similarity(q.w, s.w),
                *[
                    int(" " + w + " " in s.s)
                    for w in [
                        "is",
                        "was",
                        "born",
                        "had",
                        "by",
                        "film",
                        "served",
                        "located",
                        "from",
                        "also",
                        "played",
                        "currently",
                        "died",
                        "released",
                        "directed",
                    ]
                ],
            ]
            rows.append(a)
            lexical.append(lexical_score)
        x = np.asarray(rows, "f")
        if not len(x):
            raise ValueError("Empty title")
        levels = x[:, [0, 7, 11, 12, 16, 38, 42, 46, -15]]
        relative = levels - levels.max(0)
        left = np.vstack([np.zeros((1, levels.shape[1])), levels[:-1]])
        right = np.vstack([levels[1:], np.zeros((1, levels.shape[1]))])
        base.append(np.column_stack([x, relative, left, right]).astype("f"))
    return q, tt, sents, body, base, np.asarray(lexical, "f")


def pair_features(pool, i, j):
    q, tt, pages, body, base, _ = pool
    partner = tt[j]
    other = body[j]
    unique = q.use - partner.use - tt[i].use
    rows = []
    for s in pages[i]:
        bridge = s.use & other.use - q.use - tt[i].use - partner.use
        rows.append(
            [
                *cues(partner, s),
                *cues(partner, q),
                *cues(partner, body[i]),
                *cues(tt[i], other),
                *cues(s, other),
                *overlaps(unique, s.use),
                len((s.use & partner.use) - q.use),
                len(bridge),
                len(bridge & s.title & other.title),
                len((s.title & other.title) - q.use),
                len((s.use & q.use) - other.use),
                len(q.use - s.use - other.use),
                len(s.big & other.big - q.big),
                len(s.tri & other.tri - q.tri),
                sum(w in partner.use for w in s.w),
                s.s.find(partner.s),
            ]
        )
    v = np.asarray(rows, "f")
    u = v[:, [0, 2, 12, 48, -10, -9, -8, -7, -5, -4]]
    return np.column_stack([base[i], v, u - u.max(0)]).astype("f")
