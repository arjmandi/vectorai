"""How much can moving a complete title change a word-order score?"""

from collections import Counter

import numpy as np
from rapidfuzz.distance import LCSseq

from .accounts import WORDS
from .native import extension


def text(s):
    return tuple(WORDS.findall(s.lower()))


def interweave(a, b, target):
    dictionary = {}

    def codes(t):
        return np.fromiter((dictionary.setdefault(v, len(dictionary)) for v in t), "i4")

    x, y, z = map(codes, (a, b, target))
    return extension("interwoven").lcs(x, y, z)


def candidates(source, ids, proxy=None):
    """Only ranks of existing excerpt boundaries are eligible for a real view."""
    spans = source.excerpts(ids)
    if not spans:
        return {
            "first": 0,
            "last": 0,
            "before": 0,
            "after": 0,
            "match": 0,
            "center": 0,
            **({"proxy": 0} if proxy is not None else {}),
        }
    p = source.alignment
    credit = [p[a:b].sum() for a, b, _ in spans]
    title = text(source.title)
    joint = [
        LCSseq.similarity(title, text(s)) / max(1, len(text(s)) + len(title)) for _, _, s in spans
    ]
    top = int(np.argmax(credit))
    midpoint = (p @ np.arange(len(p))) / max(1.0e-10, p.sum())
    boundaries = (
        [0] + [(a[1] + b[0]) * 0.5 for a, b in zip(spans[:-1], spans[1:], strict=True)] + [len(p)]
    )
    out = dict(
        first=0,
        last=len(spans),
        before=top,
        after=top + 1,
        match=int(np.argmax(joint)),
        center=int(np.argmin(np.abs(np.array(boundaries) - midpoint))),
    )
    if proxy is not None:
        y = text(proxy)
        out["proxy"] = int(
            np.argmax([LCSseq.similarity(words(spans, title, i), y) for i in range(len(spans) + 1)])
        )
    return out


def words(spans, title, gap):
    if not 0 <= gap <= len(spans):
        raise ValueError("Invalid insertion")
    return (
        text(" ".join(item[2] for item in spans[:gap]))
        + title
        + text(" ".join(item[2] for item in spans[gap:]))
    )


def ceiling(source, ids, target):
    a = text(source.title)
    y = text(target)
    spans = source.excerpts(ids)
    b = text(source.render(ids, False))
    norm = max(1, len(a) + len(b) + len(y))
    at = [LCSseq.similarity(words(spans, a, k), y) for k in range(len(spans) + 1)]
    count = np.cumsum([0] + [len(text(source.words[i])) for i in ids])
    word = max(LCSseq.similarity(b[:k] + a + b[k:], y) for k in count)
    weave = interweave(a, b, y)
    matched = sum((Counter(a + b) & Counter(y)).values())
    if not max(at) <= word <= weave <= matched:
        raise ArithmeticError("Incorrect ordering of idealized readers")
    return [2 * x / norm for x in at], dict(
        gap=2 * max(at) / norm, word=2 * word / norm, weave=2 * weave / norm, bag=2 * matched / norm
    )
