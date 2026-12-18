"""Evidence for overriding a proposed yes or no. No label, edit identity or companion text."""

import re
from collections import Counter

import numpy as np

from .azalea_scope import marker
from .bluebell import CONTENT, paths, terms
from .guten import check
from .lavender import histories

FAMILIES = ("final", "depth", "full")
PREFIXES = (
    "can",
    "could",
    "would",
    "does",
    "did",
    "if",
    "is",
    "are",
    "do",
    "will",
    "might",
    "was",
    "should",
    "has",
    "must",
    "may",
    "had",
    "have",
    "were",
    "according",
    "how",
    "what",
    "when",
    "why",
)
GROUPS = tuple(
    re.compile(t, re.I)
    for t in (
        r"\b(?:not|never|no|cannot|neither|without|nobody|none|nor|unless)\b|n['’]t\b",
        r"\b(?:unlikely|possible|possibly|probably|likely|uncertain|may|might|could|impossible|presumably)\b",
        r"\b(?:if|assume|assuming|given|suppose|whether|unless|would|instead|otherwise|still)\b",
        r"\b(?:always|all|any|every|everyone|everything|only|ever|entirely|exactly|definitely|must)\b",
        r"\b(?:more|less|than|at least|before|after|about|rather|later|earlier|either|both)\b",
        r"\b(?:say|said|mention|mentions|know|known|state|stated|tell|true|conclude|infer|evidence|based|imply|explicitly|information)\b",
        r"\d+",
    )
)


def shingles(x, k):
    return {tuple(x[t : t + k]) for t in range(len(x) - k + 1)}


def lexical(question, view):
    passage = view.rendered()
    q = CONTENT.findall(question.casefold())
    p = CONTENT.findall(passage.casefold())
    a, b = terms(question), terms(passage)
    count = Counter(p)
    same = a & b
    z = [
        len(q),
        len(p),
        len(a),
        len(b),
        len(same),
        len(a - b),
        len(same) / max(1, len(a)),
        sum(count[k] for k in a),
        sum(map(marker, question.split())),
        sum(map(marker, passage.split())),
    ]
    z.extend(int(bool(q) and q[0] == t) for t in PREFIXES)
    for k in (1, 2, 3, 4):
        left, right = shingles(q, k), shingles(p, k)
        z.extend([len(left & right), len(left & right) / max(1, len(left))])
    for pattern in GROUPS:
        left = len(pattern.findall(question))
        right = len(pattern.findall(passage))
        z.extend([left, right, left * right])
    return z


def describe(item):
    views = paths(item)
    return [v.count for v in views], [lexical(item.question, v) for v in views]


def contrast(x):
    check(x.shape[-1] == 3)
    a, b, c = np.moveaxis(x, -1, 0)
    return np.stack([a - b, c - np.maximum(a, b), a >= b, c > np.maximum(a, b)], axis=-1).astype(
        "f"
    )


def vector(x):
    return x.reshape(*x.shape[:2], -1)


def prior(x):
    z = np.broadcast_to(x[:, :1], x.shape)
    return [x, z, x - z]


def features(d, form):
    check(form in FAMILIES)
    words = d["words"]
    x = contrast(d["large"])
    late = x[:, :, -1:]
    pieces = [words[:, :, None].astype("f") / 224]
    if form == "final":
        pieces.extend(prior(late))
    else:
        pieces.extend(prior(x))
        pieces.extend([np.diff(x[:, :, :, :2], axis=2)])
    if form == "full":
        small = d["small"]
        response = small[:, :, :4].swapaxes(-1, -2)
        verify = small[:, :, 4:, 0, :] - small[:, :, 4:, 1, :]
        z = np.concatenate([response.reshape(*words.shape, -1, 3), verify.swapaxes(-1, -2)], axis=2)
        signal = contrast(z)
        pieces.extend(prior(signal))
        pieces.extend([d["language"], histories(np.concatenate([late, signal], axis=2), words)])
    y = np.concatenate([vector(v) for v in pieces], axis=2)
    same = np.diff(words, axis=1) == 0
    check(y.dtype == np.float32 and np.isfinite(y).all() and (np.diff(y, axis=1)[same] == 0).all())
    return y
