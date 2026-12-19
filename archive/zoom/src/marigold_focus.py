"""Compute exact, approximate and fixed-length utilities on the same legal highlights."""

from dataclasses import dataclass
from itertools import chain

import numpy as np

from .guten import check
from .marigold import coefficients, error, response
from .native import extension

GOALS = ("raw", "balanced", "novel")
SETS = ("seven", "law")
OPTIONS = tuple(f"{k}_{j}" for k in SETS for j in GOALS) + (
    "fixed_balanced",
    "mean_balanced",
    "sentences_balanced",
)


def weights(prob, hist, max_size):
    """The length law stays conditional on the word and its copy event."""
    check(hist.shape[:2] == (len(prob), 2) and max_size >= 1)
    ref = np.arange(1, hist.shape[-1] + 1, dtype="d")
    m = np.arange(1, max_size + 1, dtype="d")
    cap = np.max(abs(error(m))) * np.max(abs(error(ref)))
    exact = 1 / (m + ref[:, None])
    representation = response(ref) @ coefficients(m).T
    check((np.abs(representation / exact - 1) <= cap + 1e-12).all())
    # Multiply in bulk to avoid separate BLAS dispatches for every word type.
    z = hist.reshape(-1, len(ref)) @ np.column_stack([ref, response(ref), exact])
    approx = z[:, 1:8] @ coefficients(m).T
    size = len(prob)
    w = np.zeros((size, 2, max_size + 1, 4))
    a = w[:, :, 1:, :]
    a[..., 0] = 1 / (m + np.array([[20], [13]]))
    a[..., 1] = (1 / (m + z[:, 0:1])).reshape(size, 2, max_size)
    a[..., 2] = approx.reshape(size, 2, max_size)
    a[..., 3] = z[:, 8:].reshape(size, 2, max_size)
    a *= 2 * prob[:, None, None, None]
    check((w >= 0).all() and np.isfinite(w).all())
    return w, cap


@dataclass
class Layout:
    windows: np.ndarray
    positions: np.ndarray
    offsets: np.ndarray
    items: np.ndarray
    size: int
    n: int

    @classmethod
    def make(cls, graph, bounds, guard, source, row):
        table = {}
        for i, k in enumerate(row.terms):
            table.setdefault(k, i)
        windows = []
        words = set()
        flat = list(chain.from_iterable(graph.levels))
        for j, view in enumerate(flat):
            for a, b in view:
                i = int(bounds.searchsorted(a, "right"))
                while a < b:
                    edge = min(b, int(bounds[i]))
                    windows.append((j, a, edge))
                    words.update(range(a, edge))
                    a = edge
                    i += 1
        order = sorted(words)
        loc = {a: i for i, a in enumerate(order)}
        positions = []
        offsets = [0]
        ids = []
        for a in order:
            sentence = guard.sentence[a]
            positions.append(
                (
                    a,
                    int(guard.left[a] == a) + int(guard.bounds[sentence] == a),
                    int(guard.right[a + 1] == a + 1) + int(guard.bounds[sentence + 1] == a + 1),
                )
            )
            ids.extend((table.get(w, -1), int(w not in row.query)) for w in source.words[a])
            offsets.append(len(ids))
        geom = np.asarray([(j, loc[a], loc[b - 1] + 1) for j, a, b in windows], "i").reshape(-1, 3)
        coords = np.asarray(positions, "i").reshape(-1, 3)
        ptr = np.asarray(offsets, "i")
        # A compact run of 48 consecutive addresses upper-bounds every legal focus length.
        width = max(1, int(np.max(ptr[np.minimum(np.arange(len(ptr)) + 48, len(ptr) - 1)] - ptr)))
        return cls(geom, coords, ptr, np.asarray(ids, "i").reshape(-1, 2), width, len(flat))

    def solve(self, ranks, prob, hist):
        u, cap = weights(prob, hist, self.size)
        loc, scores, count = extension("marigold_focus").search(
            self.n, self.windows, self.positions, self.offsets, self.items, ranks, u
        )
        check(
            scores.shape == (self.n, len(OPTIONS))
            and (scores >= 0).all()
            and np.isfinite(scores).all()
        )
        check((np.abs(scores[:, :3] - scores[:, 3:6]) <= cap * scores[:, 3:6] + 1e-10).all())
        check((scores[:, 8] <= scores[:, 1] + 1e-10).all())
        check((scores[:, 1] <= scores[:, [0, 2]].mean(1) + 1e-10).all())
        return loc, scores, count, cap

    def audit(self, loc):
        a, b = loc.transpose(2, 0, 1)
        good = (a == 0) & (b == 0)
        check((b - a <= 48).all())
        x = self.positions[:, 0]
        if len(x):
            i = x.searchsorted(a)
            j = x.searchsorted(b - 1)
            check((i < len(x)).all() and (j < len(x)).all())
            guard = self.positions[i, 1] * self.positions[j, 2]
            check(((guard > 0) | good).all() and ((guard[:, -1] == 4) | good[:, -1]).all())
            check(((x[i] == a) | good).all() and ((x[j] == b - 1) | good).all())
            for node, u, v in self.windows:
                good[node] |= (i[node] >= u) & (j[node] < v) & (a[node] < b[node])
        check(good.all())
