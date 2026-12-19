"""Limit reading a new source word separately from requiring that word to stay visible."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse


def incidence(states, n):
    counts = np.fromiter(map(len, states), int, count=len(states))
    columns = np.fromiter((i for s in states for i in s), int, count=counts.sum())
    if not len(states) or (len(columns) and (columns.min() < 0 or columns.max() >= n)):
        raise ValueError("Invalid source addresses")
    x = sparse.csr_matrix(
        (np.ones(len(columns), dtype="i4"), columns, np.r_[0, counts.cumsum()]),
        shape=(len(states), n),
    )
    if not x.has_canonical_format:
        raise ValueError("Addresses in a display must be distinct and sorted")
    return x


@dataclass(frozen=True)
class Decision:
    index: tuple[int, int, int]
    value: float
    regret: float
    unique: int
    hidden: int
    pinned: bool


class History:
    """Three views. A path is an ordered triple with a one-sentence initial view.

    Materialize costs for a modest finite candidate graph only. Cap the state count to
    prevent accidental cubic use in a large collection. A passage may return after being
    folded. Its words count once in the union, even if it is visible twice.
    """

    def __init__(self, vertices, lens, max_paths=5_000_000):
        lens = np.asarray(lens)
        if (
            lens.ndim != 1
            or not np.issubdtype(lens.dtype, np.integer)
            or not np.all((lens > 0) & (lens < 1_000_000))
        ):
            raise ValueError("Each source interval has positive integer cost")
        if len(vertices) != 3 or any(len(x) > 1 for x in vertices[0]):
            raise ValueError("Requires three levels starting with at most one sentence")
        self.shape = tuple(map(len, vertices))
        if np.prod(self.shape, dtype=object) > max_paths:
            raise ValueError("Too many candidate paths for the in-memory decoder")
        a, b, c = [incidence(v, len(lens)) for v in vertices]
        n, m, k = map(lambda x: x @ lens, [a, b, c])
        if max(x.max() for x in [n, m, k]) > 100_000_000:
            raise ValueError("Display too large")
        ab = (a.multiply(lens) @ b.T).toarray()
        ac = (a.multiply(lens) @ c.T).toarray()
        bc = (b.multiply(lens) @ c.T).toarray()
        x = n[:, None] - ab
        y = n[:, None] - ac
        z = m[:, None] - bc
        self.hidden = (x[:, :, None] + z[None, :, :]).astype("i4")
        self.pinned = (x[:, :, None] == 0) & (y[:, None, :] == 0)
        self.unique = (
            (k[None, :] + z)[None, :, :] + np.minimum(x[:, :, None], y[:, None, :])
        ).astype("i4")

    def utility(self, u):
        if len(u) != 3:
            raise ValueError("Expected three scores")
        a, b, c = [np.asarray(z, dtype="d") for z in u]
        if any(
            z.shape != (n,) or not np.isfinite(z).all()
            for z, n in zip([a, b, c], self.shape, strict=True)
        ):
            raise ValueError("Scores must be finite")
        return a[:, None, None] + b[None, :, None] + c[None, None, :]

    def choose(self, scores, cap=None, pin=False, allowance=None):
        """First restrict exposure and pins. If supplied, use a budget for *predicted*
        quality loss in exchange for minimum folded words, breaking ties on quality.
        Regret is measured relative to the best path within the requested restrictions.
        """
        scores = np.asarray(scores)
        if scores.shape != self.shape or not np.isfinite(scores).all():
            raise ValueError("Scores and graph disagree")
        if cap is not None and (not isinstance(cap, (int, np.integer)) or cap < 0):
            raise ValueError("Invalid maximum exposure")
        ok = self.unique <= cap if cap is not None else np.ones(self.shape, dtype=bool)
        if pin:
            ok &= self.pinned
        if not ok.any():
            raise ValueError("No feasible view within the total exposure budget")
        best = scores.max(where=ok, initial=-np.inf)
        if allowance is not None:
            if not np.isfinite(allowance) or allowance < 0:
                raise ValueError("Invalid forecast allowance")
            ok &= scores >= best - allowance
            ok &= self.hidden == self.hidden.min(where=ok, initial=np.iinfo("i4").max)
        loc = tuple(map(int, np.unravel_index(np.where(ok, scores, -np.inf).argmax(), self.shape)))
        return Decision(
            loc,
            float(scores[loc]),
            float(best - scores[loc]),
            int(self.unique[loc]),
            int(self.hidden[loc]),
            bool(self.pinned[loc]),
        )
