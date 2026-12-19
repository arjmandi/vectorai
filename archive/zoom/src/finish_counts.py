"""Estimate missing sources from the question and the unreviewed logits alone."""

import re

import numpy as np
from scipy.special import expit, softmax

FORMS = (
    "and",
    "in",
    "to",
    "with",
    "of",
    "as",
    "what",
    "who",
    "where",
    "when",
    "why",
    "how",
    "which",
    "between",
    "both",
    "accord",
    "connect",
    "link",
    "relat",
    "eviden",
    "paragraph",
    "passage",
    "reveal",
    "signif",
    "common",
    "refer",
    "event",
)
COUNTS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64, 128, 512)


def cues(question):
    words = re.findall(r"\w+", question)
    if not words:
        raise ValueError("Missing query")
    full = [w.lower() for w in words]
    return [
        len(question),
        len(words),
        len(set(full)),
        question.count(","),
        sum(w.istitle() for w in words[1:]),
        sum(w.isdigit() for w in words),
        *(sum(w.startswith(t) if len(t) > 4 else w == t for w in full) for t in FORMS),
    ]


def inputs(questions, logits):
    a = np.asarray(logits, "d")
    if a.shape != (len(questions), 512) or not np.isfinite(a).all() or len(a) < 1:
        raise ValueError("Check count inputs")
    x = np.sort(a, axis=1)[:, ::-1]
    y = softmax(x, axis=1)
    parts = [np.array([cues(q) for q in questions]), x[:, :12], x[:, :1] - x[:, 1:12]]
    for v in (expit(x), y, softmax(x * 0.5, 1)):
        parts.extend([v.cumsum(1)[:, np.array(COUNTS) - 1], (v * (1 - v)).sum(1)[:, None]])
    return np.concatenate(parts, axis=1).astype("f")


def counts(labels, probability):
    col = np.asarray(labels)
    p = np.asarray(probability, "d")
    if (
        col.ndim != 1
        or not len(col)
        or col.dtype.kind not in "iu"
        or not np.array_equal(col, np.unique(col))
        or col.min() < 5
        or col.max() >= 25
        or np.any(col % 5 > col // 5)
        or p.ndim != 2
        or p.shape[1] != len(col)
        or p.min() < 0
        or not np.isfinite(p).all()
        or not np.allclose(p.sum(1), 1.0, atol=1e-10, rtol=0.0)
    ):
        raise ValueError("Invalid source count distribution")
    table = np.zeros((len(p), 5, 5))
    table[:, col // 5, col % 5] = p
    return table


def match(old_ids, new_ids, paid):
    """The cached reviewer is a function of one question and one exact paragraph.

    Only reuse an answer with the right source ID on this same question.
    """
    src, dst, take = np.asarray(old_ids), np.asarray(new_ids), np.asarray(paid)
    if (
        src.ndim != 2
        or dst.ndim != 2
        or len(src) != len(dst)
        or not src.size
        or not dst.size
        or dst.shape != take.shape
        or take.dtype != bool
        or any(
            t.dtype.kind not in "ui" or np.any(t < 0) or np.any(np.diff(np.sort(t), axis=1) == 0)
            for t in (src, dst)
        )
    ):
        raise ValueError("Invalid addresses")
    i, j = np.nonzero(take)
    same = src[i] == dst[i, j, None]
    yes = same.any(axis=1)
    hit = (i[yes], j[yes])
    missing = (i[~yes], j[~yes])
    return hit, same[yes].argmax(axis=1), missing
