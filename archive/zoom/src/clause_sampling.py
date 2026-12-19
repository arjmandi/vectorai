"""Exact per-document sufficient statistics for resampling the menu task."""

import numpy as np

from .clause_metric import pr


def pooled(doc, y, score, draw):
    """Precision at the last positive threshold crossing 80% recall, including ties.

    All scores in a document share a multiplicity. There can be many negative rows
    between positive replies. Only positive-score thresholds can cross a new recall.
    """
    if len(doc) == 0 or not y.any():
        return np.full(len(draw), np.nan)
    desc = np.argsort(-score.astype(float), kind="stable")
    real = desc[y[desc]]
    levels = -score[real].astype(float)
    start = np.r_[True, levels[:-1] != levels[1:]]
    thresholds = levels[start]
    # At every positive level, include all rows at the same or higher score.
    ranks = np.searchsorted(thresholds, -score.astype(float), side="left")
    totals = np.zeros((len(thresholds) + 1, draw.shape[1]), np.int32)
    np.add.at(totals, (ranks, doc), 1)
    np.cumsum(totals, axis=0, out=totals)
    pos_doc = doc[real]
    ends = np.r_[np.flatnonzero(start)[1:] - 1, len(real) - 1]
    result = np.empty(len(draw))
    for j in range(0, len(draw), 256):
        block = draw[j : j + 256]
        tp = np.cumsum(block[:, pos_doc], axis=1, dtype=np.int64)[:, ends]
        level = np.argmax(5 * tp >= 4 * tp[:, [-1]], axis=1)
        hits = np.take_along_axis(tp, level[:, None], axis=1)[:, 0]
        all_items = np.einsum("ij,ij->i", totals[level], block, dtype=np.int64)
        result[j : j + len(block)] = np.where(hits > 0, hits / np.maximum(all_items, 1), np.nan)
    return result


def estimate(book, answers, score, guess, draw):
    y = answers.tag
    truth = answers.marked
    if not (score.shape == truth.shape and y.shape == guess.shape and np.isfinite(score).all()):
        raise ValueError("Missing or invalid predictions")
    idx = np.asarray(draw)
    if (
        idx.ndim != 2
        or len(idx) == 0
        or idx.shape[1] != len(book)
        or idx.dtype.kind not in "ui"
        or np.any(idx < 0)
        or not np.all(idx.sum(1))
    ):
        raise ValueError("Document multiplicities must be valid")
    idx = idx.astype(np.int64)
    pos = y != 0
    count = idx @ pos.sum(1)
    per_doc = np.zeros(len(book))
    for i, j in zip(*pos.nonzero(), strict=True):
        r = book.rows[i]
        per_doc[i] += pr(truth[r, j], score[r, j])[0]
    scores = {
        "acc": (idx @ (guess == y).sum(1)) / (idx.sum(1) * y.shape[1]),
        "map": np.where(count > 0, (idx @ per_doc) / np.maximum(count, 1), np.nan),
    }
    for k, key in enumerate(("n", "e", "c")):
        actual = idx @ (y == k)
        predicted = idx @ (guess == k)
        good = idx @ ((y == k) & (guess == k))
        valid = (actual > 0).sum(1)
        scores[key] = np.where(
            valid > 0,
            np.sum(2 * good / np.maximum(1, actual + predicted), axis=1) / np.maximum(valid, 1),
            np.nan,
        )
    doc = np.repeat(np.arange(len(book)), np.diff(book.ptr))
    all_rows = np.broadcast_to(doc[:, None], truth.shape)
    marked = pos[doc]
    scores["p80"] = pooled(all_rows[marked], truth[marked], score[marked], idx)
    scores["p80all"] = pooled(all_rows.ravel(), truth.ravel(), score.ravel(), idx)
    scores["mean"] = np.mean([scores[k] for k in ("map", "p80", "acc", "e", "c")], axis=0)
    return scores
