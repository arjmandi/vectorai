"""Paired F1 changes, keeping an entire property or repeated source together."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse


@dataclass
class Panel:
    count: int
    freq: np.ndarray
    totals: object
    largest: int
    columns: int
    folds: int

    @classmethod
    def build(cls, values, groups):
        """One matrix per fold with shape (requests, methods, 4)."""
        if not len(values) == len(groups) > 0 or not len(values[0]):
            raise ValueError("Invalid panels")
        m = values[0].shape[1]
        unique, ids = np.unique(np.concatenate(groups), return_inverse=True)
        k = len(unique)
        ids = ids.ravel()
        p = 0
        parts = []
        width = len(values) * m * 4
        for mat, cluster in zip(values, groups, strict=True):
            if mat.shape != (len(cluster), m, 4):
                raise ValueError("Inconsistent rows")
            n = len(mat)
            ind = ids[p : p + n]
            row = sparse.csr_matrix((np.ones(n, "i"), (ind, np.arange(n))), shape=(k, n))
            parts.append(sparse.csr_matrix(row @ mat.reshape(n, -1)))
            p += n
        all_ = sparse.hstack(parts, format="csr")
        if all_.shape != (k, width):
            raise ValueError("Mismatched axes")
        # A draw does not distinguish groups having the very same effect on every total.
        flat = all_.toarray().astype(np.int32)
        flattened = np.ascontiguousarray(flat).view(np.dtype((np.void, width * 4))).reshape(-1)
        _, selected, counts = np.unique(flattened, return_index=True, return_counts=True)
        subset = sparse.csr_matrix(flat[selected].astype(float))
        return cls(k, counts, subset, int(np.bincount(ids).max()), m, len(values))

    def scores(self, weights):
        v = (self.totals.T @ np.asarray(weights, dtype=float).T).T.reshape(
            -1, self.folds, self.columns, 4
        )
        tp, tn, p, a = np.moveaxis(v, -1, 0)
        return np.stack(
            [tp / np.maximum(p, 1), tp / np.maximum(a, 1), 2 * tp / np.maximum(a + p, 1)], axis=-1
        ).mean(axis=1)

    def simulate(self, draws=5000, seed=31161, block=64):
        if draws < 1 or block < 1:
            raise ValueError("Check draw count")
        rng = np.random.default_rng(seed)
        out = []
        for i in range(0, draws, block):
            w = rng.multinomial(self.count, self.freq / self.count, size=min(block, draws - i))
            out.append(self.scores(w))
        return self.scores(self.freq[None])[0], np.vstack(out)


def effects(arms, comparisons, values, groups, seed=31161, draws=5000, family=6):
    if family < 1:
        raise ValueError("Check family size")
    batch = Panel.build(values, groups)
    point, replay = batch.simulate(seed=seed, draws=draws)
    results = []
    for a, b, primary in comparisons:
        i, j = arms.index(a), arms.index(b)
        for k, metric in enumerate(("precision", "recall", "f1")):
            delta = replay[:, i, k] - replay[:, j, k]
            lo, hi = np.quantile(delta, [0.025, 0.975])
            adj_l, adj_h = np.quantile(delta, [0.025 / family, 1 - 0.025 / family])
            results.append(
                dict(
                    method=a,
                    reference=b,
                    primary=bool(primary and metric == "f1"),
                    metric=metric,
                    value=point[i, k],
                    control=point[j, k],
                    diff=point[i, k] - point[j, k],
                    lo=lo,
                    hi=hi,
                    adjusted_lo=adj_l,
                    adjusted_hi=adj_h,
                    groups=batch.count,
                    largest=batch.largest,
                    statistics=len(batch.freq),
                    draws=draws,
                    family=family,
                    seed=seed,
                )
            )
    return results
