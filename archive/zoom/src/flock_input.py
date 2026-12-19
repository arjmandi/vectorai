"""Per-request scores for the same eligible addresses in a common book coordinate."""

from dataclasses import dataclass

import numpy as np

from .data import CACHE, key
from .extent import Panel, combine, inputs
from .reciprocal import Graph
from .reciprocal_view import logistic
from .rooted_features import cues

DIR = CACHE / "flock"
SEED = 8923
FLOOR = 1e-7


def ranking(score, ids):
    idx = np.lexsort((ids, -score))
    rank = np.empty_like(idx)
    rank[idx] = np.arange(1, len(ids) + 1)
    return rank


def summarize(score, ids):
    return [score, score.max() - score, ranking(score, ids)]


def sparse(ids, x, j, paid):
    """Align the sparse results to all eligible addresses, including prior omissions."""
    z = x.ids[j]
    loc = np.searchsorted(ids, z)
    seen = (loc < len(ids)) & (ids[np.minimum(loc, len(ids) - 1)] == z)
    if not np.array_equal(seen, x.cost[j] >= 30):
        raise ValueError("Check nominated IDs")
    a = np.full((len(ids), 14), -100.0, "f")
    a[:, 0] = 0
    a[:, [3, 6, 9]] = 513.0
    k = 1
    for v in (x.scores[j], paid[j], x.original[j]):
        a[loc[seen], k : k + 3] = np.column_stack(summarize(v, z))[seen]
        k += 3
    a[loc[seen], 0] = 1
    a[loc[seen], 10:] = x.role[j, seen]
    return a


def row(x, y, j, words, paid, ids):
    p = logistic(y["marginal"][j])
    graph = Graph(p, logistic(y["linked"][j]))
    u = graph.incoming()
    score = np.log(p + 16 * u)
    places = y["ids"][j]
    cols = [m for v in (np.log(p), np.log(u), score) for m in summarize(v, places)]
    links = graph.forward
    cols.extend([links.max(0), (p[: graph.k, None] * links).max(0), graph.backward.max(0)])
    order = np.argsort(places)
    if not np.array_equal(places[order], ids):
        raise ArithmeticError("Wrong universe")
    # Use only the few strongest and weakest values for context.
    q = cues(x.qs[j])
    repeated = [
        len(ids),
        len(x.docs),
        *[q[k] for k in (0, 1, 2, 4, 6, 8, 10, 11)],
        score.max(),
        score.max() - score.min(),
        u.sum(),
        p.sum(),
        paid[j].max(),
    ]
    a = np.column_stack(
        (
            words[ids],
            ids / len(words),
            sparse(ids, x, j, paid),
            np.column_stack(cols)[order],
            np.broadcast_to(repeated, (len(ids), len(repeated))),
        )
    ).astype("f")
    return a, score[order]


@dataclass
class Material:
    panel: Panel
    ids: np.ndarray
    address: np.ndarray
    design: np.ndarray
    score: np.ndarray

    @classmethod
    def build(cls, x, y, paid):
        words = np.array([len(p.split()) for p in x.docs])
        ids = np.flatnonzero(words >= 30)
        if paid.shape != x.ids.shape or not np.isfinite(paid).all() or len(ids) < 512:
            raise ValueError("Check paid scores and universe")
        p, addresses = inputs(x, y)
        n = len(x.qs)
        if not np.array_equal(np.sort(p.ticket), p.ticket) or len(np.unique(p.ticket)) != n:
            raise ValueError("Question order must be by digest")
        design = np.empty((n, len(ids), 43), dtype="f")
        score = np.empty((n, len(ids)))
        for j in range(n):
            design[j], score[j] = row(x, y, j, words, paid, ids)
            if not np.array_equal(ids[np.lexsort((ids, -score[j]))[:512]], addresses[j]):
                raise ArithmeticError("Lost a full-precision rank")
        if not np.isfinite(design).all():
            raise ArithmeticError("Invalid features")
        return cls(p, ids, addresses, design, score)


def redacted(samples):
    return combine([s.panel for s in samples])


def saved(book):
    return DIR / f"forecast-{book}.npz"


def audit_requests(questions):
    keys = [key(q) for q in questions]
    if keys != sorted(keys) or len(set(keys)) != len(keys):
        raise ValueError("Nonunique or unordered stream")
