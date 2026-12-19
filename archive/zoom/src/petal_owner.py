"""Assign one owner to each past state, while keeping native key positions."""

from dataclasses import dataclass

import numpy as np

from .petal import check


@dataclass(frozen=True)
class Strip:
    keys: np.ndarray
    queries: np.ndarray
    mask: np.ndarray

    @property
    def products(self):
        return self.queries.size * self.keys.shape[1]


@dataclass(frozen=True)
class Owner:
    restore: np.ndarray
    strips: tuple[Strip, ...]

    @classmethod
    def make(cls, tree, last=False, threshold=32):
        leaves = tree.leaves
        ancestor = tree.mask[leaves]
        n, m = ancestor.shape
        paths = np.arange(n)[:, None]
        owned = np.where(ancestor, paths, -1 if last else n)
        assigned = owned.max(0) if last else owned.min(0)
        check((assigned >= 0).all() and (assigned < n).all())
        count = np.bincount(assigned, minlength=n)
        end = ancestor.sum(1)
        start = end - count
        check((start >= 0).all() and (count >= 1).all())
        # Ownership is a terminal segment of every path, regardless of ties or order.
        check(
            np.array_equal(
                assigned[None, :] == paths, ancestor & (tree.positions[None, :] >= start[:, None])
            )
        )
        restore = np.full(m, -1, dtype="i")
        strips = []
        offset = 0
        for use in (count <= threshold, count > threshold):
            if not np.any(use):
                continue
            j = np.flatnonzero(use)
            a, b = start[j], end[j]
            k = int(b.max())
            q = min(k, max(32, int(count[j].max())))
            keys = np.full((len(j), k), -1, "i")
            x, y = np.nonzero(ancestor[j])
            keys[x, tree.positions[y]] = y
            check(np.array_equal(keys >= 0, np.arange(k)[None, :] < b[:, None]))
            keys[keys < 0] = 0
            pos = a[:, None] + np.arange(q)[None, :]
            live = pos < b[:, None]
            pos = np.where(live, pos, 0).astype("i")
            uid = np.arange(len(j))[:, None] * k + pos
            queries = uid.astype("i")
            mask = pos[:, None, :, None] >= np.arange(k)[None, None, None, :]
            check(mask.any(axis=-1).all())
            # No padding or foreign positions may participate in a live output.
            owner = keys.reshape(-1)[uid]
            check(
                np.array_equal(assigned[owner[live]], np.broadcast_to(j[:, None], live.shape)[live])
            )
            check(np.array_equal(tree.positions[owner[live]], pos[live]))
            check((restore[owner[live]] == -1).all())
            restore[owner[live]] = offset + np.flatnonzero(live)
            offset += queries.size
            strips.append(Strip(keys, queries, mask))
        check((restore >= 0).all() and len(set(restore)) == m)
        return cls(restore, tuple(strips))

    def verify(self, tree):
        indices = []
        for f in self.strips:
            for i, ids in enumerate(f.keys):
                for j, p in enumerate(f.queries[i]):
                    given = ids[f.mask[i, 0, j]]
                    node = f.keys.ravel()[p]
                    # Also check every unused padded query. It repeats the first position.
                    check(np.array_equal(np.flatnonzero(tree.mask[node]), given))
                    indices.append(node)
        check(np.array_equal(np.array(indices)[self.restore], np.arange(len(tree.ids))))
        return self
