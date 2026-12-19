"""Exact first and second moments of reallocating budgets within each book."""

import numpy as np

from .guten import check


def moments(outputs, counts):
    x = np.asarray(outputs)
    n, m = counts.shape
    check(n > 0 and m > 1 and x.ndim == 4 and x.shape[:2] == counts.shape and x.shape[-1] > 0)
    check(counts.dtype.kind in "iu" and (counts >= 0).all() and (counts < x.shape[2]).all())
    take = x[np.arange(n)[:, None, None], np.arange(m)[None, :, None], counts[:, None, :]].astype(
        "d"
    )
    a = take.mean(2, keepdims=True)
    b = take.mean(1, keepdims=True)
    u = take - a - b + a.mean(1, keepdims=True)
    return a[:, :, 0].sum(1), np.einsum("bijn,bijm->bnm", u, u) / (m - 1)


def redistribute(outputs, counts, seed, size, block=64):
    x = np.asarray(outputs)
    n, m = counts.shape
    check(block > 0 and size > 0 and x.shape[:2] == counts.shape and x.ndim == 4)
    check(counts.dtype.kind in "iu" and (counts >= 0).all() and (counts < x.shape[2]).all())
    rng = np.random.default_rng(seed)
    answer = []
    for i in range(0, size, block):
        c = np.broadcast_to(counts, (min(size - i, block), n, m))
        group = rng.permuted(c, axis=2)
        check(np.all(group.sum(2) == c.sum(2)))
        picked = x[np.arange(n)[None, :, None], np.arange(m)[None, None, :], group]
        answer.append(picked.sum((1, 2)))
    return np.concatenate(answer)
