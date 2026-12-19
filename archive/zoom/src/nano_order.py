"""Deterministic rank fusion and retrieval scores with corpus-index tie breaking."""

import numpy as np

from .library_search import order, take


def check(ids, docs):
    if (
        ids.ndim != 2
        or not ids.size
        or ids.dtype.kind not in "iu"
        or ids.min() < 0
        or ids.max() >= docs
        or (np.diff(np.sort(ids, axis=1), axis=1) == 0).any()
    ):
        raise ValueError("Check ranking IDs")
    return ids


def ranking(score, k):
    if (
        score.ndim != 2
        or not len(score)
        or not np.isfinite(score).all()
        or not 0 < k <= score.shape[1]
    ):
        raise ValueError("Check scores and width")
    return order(score, k).astype("i")


def rerank(ids, logits):
    if (
        logits.ndim != 2
        or len(logits) != len(ids)
        or not 1 <= logits.shape[1] <= ids.shape[1]
        or not np.isfinite(logits).all()
    ):
        raise ValueError("Check prefix scores")
    w = logits.shape[1]
    result = ids.copy()
    result[:, :w] = take(ids, np.lexsort((ids[:, :w], -logits), axis=1))
    return result


def fuse(parts, docs, constant=60):
    # All available ranks account for one vote per reader, absent items score zero.
    if not len(parts) or constant < 0 or any(a.shape != parts[0].shape for a in parts):
        raise ValueError("Empty or incompatible rankings")
    n, k = parts[0].shape
    score = np.zeros((n, docs), "d")
    value = 1 / (constant + np.arange(1, k + 1))
    for ids in parts:
        score[np.arange(n)[:, None], check(ids, docs)] += value
    return ranking(score, k)


NAMES = ("ndcg10", "mrr10", "r10", "r100")


def measure(ids, truth):
    if ids.ndim != 2 or len(ids) != len(truth) or ids.shape[1] < 100:
        raise ValueError("Require one ranking at depth 100 per query")
    top = ids[:, :100]
    if (np.diff(np.sort(top, axis=1), axis=1) == 0).any():
        raise ValueError("Duplicate retrieval ID")
    sizes = np.array(list(map(len, truth)))
    if not sizes.min() > 0:
        raise ValueError("Remove ungraded queries first")
    hits = np.array([[j in y for j in line] for line, y in zip(top.tolist(), truth, strict=True)])
    doc = hits[:, :10]
    p = np.arange(1, 11)
    gain = 1 / np.log2(1 + p)
    best = np.cumsum(gain)[np.minimum(sizes, 10) - 1]
    return np.column_stack(
        (doc @ gain / best, (doc / p).max(1), doc.sum(1) / sizes, hits.sum(1) / sizes)
    )
