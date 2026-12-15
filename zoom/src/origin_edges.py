"""A per-book word index and a sparse per-request conditional feature callback."""

import numpy as np
from scipy.special import softmax

from .connections import words
from .native import extension
from .origin_features import mat, signals


def kernel(bank, prices, dense):
    m = bank.matrix
    if not m.has_sorted_indices or not m.has_canonical_format or not np.all(m.data == 1):
        raise ValueError("Expected sorted binary word occurrences")
    return extension("origin_edges").Kernel(
        m.indptr, m.indices, prices, np.column_stack(bank.weights), dense
    )


class Batch:
    def __init__(self, requests):
        self.requests = requests
        self.ids = np.stack([r.ids for r in requests])
        self.cost = np.stack([r.cost for r in requests])
        self.x = np.stack([signals(r) for r in requests])
        self.prior = self.x[:, :, 0].astype("d")
        if not np.isfinite(self.x).all() or self.x.shape[-1] != 73:
            raise ValueError("Unexpected node features")
        self.extra = None

    def prepare(self):
        requests = self.requests
        mask = np.stack([r.mask for r in requests]).astype("u1")
        strength = np.stack([mat(t.vec, t.q[None, :]).ravel() for t in requests])
        if mask.shape[-1] != 32 or mask.max() > 1:
            raise ValueError("Expected binary topic incidences")
        weights = np.stack(
            [[softmax(sharp * t.weights).astype("f") for sharp in (0.25, 1.0)] for t in requests]
        )
        adjusted = weights / np.maximum(
            np.stack([r.df for r in requests]).astype("f")[:, None, :], 1.0
        )
        total = np.stack([np.sum(mask * weights[:, k, None, :], axis=2) for k in range(2)], axis=2)
        vocab = requests[0].bank.vocab
        named = np.zeros((len(requests), len(vocab)), "u1")
        for q, t in enumerate(requests):
            if t.bank is not requests[0].bank:
                raise ValueError("Group requests by book")
            active = {v.casefold() for v in words(t.text)}
            named[q, [vocab[k] for k in active if k in vocab]] = 1
        self.extra = strength, total, mask, weights, adjusted, named
        if not all(np.isfinite(v).all() for v in self.extra):
            raise ValueError("Nonfinite topic signals")

    def design(self, model, q, i, j):
        if self.extra is None:
            self.prepare()
        return model.edges(q, i, j, self.ids, self.x, *self.extra)
