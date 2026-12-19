"""Separate lexical priors from evidence that costs one document build per book."""

import numpy as np

from .guide_rank import channel, collect, contrast, standard

LEXICAL = ("bm", "tfidf", "stem", "bigrams", "characters", "count", "summed", "rare")
EXPERTS = ("dense", "late", "both")
TOP = 8
BACKGROUND = 16


def anchors(signal, sizes):
    n, m = signal.shape
    if len(sizes) != m or m < BACKGROUND:
        raise ValueError("Check guide inventory")
    # Same reference population in all questions for this edition. A passage
    # serving two roles is read once and included in both moments.
    h = np.argsort(-signal, axis=1, kind="stable")[:, :TOP]
    order = np.argsort(sizes, kind="stable")
    b = order[((np.arange(BACKGROUND) + 0.5) * m / BACKGROUND).astype(int)]
    return np.column_stack([h, np.broadcast_to(b, (n, BACKGROUND))])


def lexical(features, sizes, questions):
    m = len(sizes)
    n = len(questions)
    sizes = np.asarray(sizes)
    if sizes.min() <= 0 or n == 0:
        raise ValueError("Empty sources")
    approx = standard(features["bm"]) + standard(features["tfidf"])
    result = np.empty((n, m, 4 + 6 * (len(LEXICAL) + 1)), dtype="f")
    result[..., 0] = sizes
    result[..., 1] = sizes / sizes.mean()
    result[..., 2:4] = np.asarray([(len(t.split()), t.lower().count(" and ")) for t in questions])[
        :, None
    ]
    for i, key in enumerate((*LEXICAL, "rough")):
        x = approx if key == "rough" else features[key]
        y = standard(x)
        pos = np.empty(x.shape, dtype=np.int64)
        # Assign identical scores the same rank, using the count strictly above.
        ordered = np.sort(-x, axis=1)
        for j in range(len(x)):
            pos[j] = np.searchsorted(ordered[j], -x[j])
        off = 4 + 6 * i
        result[..., off] = x
        result[..., off + 1] = y
        result[..., off + 2] = y - y.max(1, keepdims=True)
        result[..., off + 3] = x.max(1, keepdims=True)
        result[..., off + 4] = pos
        result[..., off + 5] = x.mean(1, keepdims=True)
    return result, anchors(approx, sizes)


def background(v, ids):
    guided = collect(v, ids)
    return channel(guided[:, :TOP], guided[:, TOP:])


def bge(x, params):
    a, b, c, d, e, f, g = params
    total = x.sum(-1, keepdims=True)
    return np.concatenate(
        [
            x,
            (x - a) / b,
            (x - e) / b,
            (x - g) / b,
            (total - c) / d,
            (total - f) / d,
            x[..., 0:1] - x[..., 1:2],
        ],
        axis=-1,
    ).astype("f")


def expensive(x, params, part):
    if part == "dense":
        return bge(x, params)
    if part == "late":
        return contrast(x, params)
    raise ValueError(part)


def combine(lex, dense, late, kind):
    if kind == "lex":
        return lex
    parts = [lex]
    if kind in ("dense", "both"):
        parts.append(dense)
    if kind in ("late", "both"):
        parts.append(late)
    if kind not in EXPERTS:
        raise ValueError("Unknown observation")
    return np.concatenate(parts, axis=-1)
