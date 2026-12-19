"""Launch address predictions for allocated query-passage pairs. Suppressed entries have no logits."""

import mlx.core as mx
import numpy as np

from .address_kernel import kernel
from .aperture import lookup


def predict(head, q, d, ids, count, batch=128):
    n, k = ids.shape
    if (
        count.ndim != 1
        or count.dtype.kind not in "iu"
        or len(count) != n
        or count.min() < 1
        or count.max() > k
        or batch < 1
    ):
        raise ValueError("Check authorized address counts")
    x, query, mask = lookup(q, np.arange(n))
    qi = head.query(x, mask, mx.array(q.ref))
    requests, rank = np.nonzero(np.arange(k)[None, :] < count[:, None])
    token = ids[requests, rank]
    length = d.length[token]
    order = np.argsort(length, kind="stable")
    # Coordinates on the masked tail are placeholders for bounds validation alone.
    # No caller has permission to dereference those coordinates.
    result = np.zeros((n, k, 6), "d")
    result[:, :, 1] = 1.0
    states = [None] * (n * k)
    padded = 0
    for start in range(0, len(order), batch):
        ix = order[start : start + batch]
        article, name, ok = lookup(d, token[ix])
        subset = mx.array(requests[ix].astype("i"))
        logs = head.forward([v[subset] for v in qi], query[subset], mask[subset], article, name, ok)
        value = np.array(logs.astype(mx.float32))
        result[requests[ix], rank[ix]] = kernel().anchors(value, length[ix], 30)
        for j, r in enumerate(ix):
            states[requests[r] * k + rank[r]] = value[j, : length[r]].copy()
        padded += value.shape[0] * value.shape[1]
    return result, states, dict(addresses=len(order), scanned=int(length.sum()), scan_padded=padded)
