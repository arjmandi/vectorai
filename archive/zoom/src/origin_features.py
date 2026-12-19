"""Inference data for the first visible supporter and for later evidence."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, softmax

from .library_route import quantity


def sample(hit, rng, early=64, tail=80):
    """Keep every positive and sample late negatives with known inclusion probabilities."""
    y = np.asarray(hit)
    if y.ndim != 1 or y.dtype != bool or not 1 <= early < len(y) or tail < 1:
        raise ValueError("Check ordered relevance labels")
    keep = y.copy()
    keep[:early] = True
    far = np.flatnonzero(~keep)
    w = np.ones(len(y), "f")
    if len(far) > tail:
        use = rng.choice(far, size=tail, replace=False)
        keep[use] = True
        w[use] = len(far) / tail
    else:
        keep[:] = True
    return np.flatnonzero(keep), w[keep]


def first(hit):
    x = np.asarray(hit)
    if x.ndim != 1 or x.dtype != bool or not len(x):
        raise ValueError("Expected distinct relevance labels")
    return int(np.argmax(x)) if x.any() else len(x)


def signals(t):
    x = t.x.astype("d")
    a = expit(x)
    n = len(x)
    if n < 32:
        raise ValueError("Expected at least 32 candidates")
    b = softmax(x)
    v = quantity([t.text])[0]
    q = np.r_[
        v[:14],
        v[[14, 15, 16, 17, 18, 19, 20, 21, 22, 32]],
        x[[0, 1, 2, 3, 7, 15, 31, -1]],
        a.sum(),
        b[0],
        np.sum(b**2),
        np.sum(b * np.log(b + 1e-30)),
    ]
    step = np.r_[0, np.diff(x)]
    before = np.r_[0, a.cumsum()[:-1]]
    top = np.column_stack(
        [
            step,
            np.r_[np.diff(x), 0],
            before,
            before / np.maximum(np.arange(n), 1),
            np.cumsum(a[::-1])[::-1],
            np.r_[0, b.cumsum()[:-1]],
        ]
    )
    node = t.nodes()
    return np.column_stack([node, top, np.broadcast_to(q, (n, len(q)))]).astype("f")


def mat(a, b):
    # The same reduction for a single row as for a batch. This guards tree split decisions.
    return np.einsum("ik,jk->ij", a, b, optimize=False, dtype="d").astype("f")


def topics(t, roots):
    x = t.mask.astype("f")
    u = x[roots]
    ans = []
    freq = np.maximum(1, t.df.astype("f"))
    for sharp in (0.25, 1.0):
        w = softmax(sharp * t.weights).astype("f")
        shared = mat(u * w, x)
        v = np.sum(x * w, axis=1)
        a = v[roots, None]
        b = v[None, :]
        ans.extend(
            [
                shared,
                shared / (a + 0.01),
                shared / (b + 0.01),
                mat(u * (w / freq), x),
                a + b - 2 * shared,
            ]
        )
    for stop in (1, 3, 8, 32):
        ans.append(mat(u[:, :stop], x[:, :stop]))
    return ans


def compare(t, r):
    strength = mat(t.vec, t.q[None, :]).ravel()
    d = mat(t.vec[r], t.vec)
    off = t.ids[r, None] - t.ids[None, :]
    rows = [
        d,
        np.abs(off),
        np.sign(off),
        d - strength[None, :],
        d - strength[r, None],
        t.cost[r, None] / t.cost[None, :],
        t.x[r, None] - t.x[None, :],
        t.x[r, None] + t.x[None, :],
    ]
    rows.extend(topics(t, r))
    rows.extend(t.bank.links(t.ids, r, t.text))
    return np.stack(rows, axis=-1).astype("f")


@dataclass
class Material:
    t: object
    x: np.ndarray

    @classmethod
    def from_request(cls, t):
        x = signals(t)
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite individual features")
        return cls(t, x)

    def inputs(self, r, kind="link", ix=None):
        r = np.asarray(r)
        n = len(self.x)
        if (
            r.ndim != 1
            or r.dtype.kind not in "iu"
            or not len(r)
            or min(r) < 0
            or max(r) >= n
            or kind not in ("given", "link")
        ):
            raise ValueError("Invalid origin selection")
        t = self.t
        a = self.x if ix is None else self.x[ix]
        candidate = np.broadcast_to(a, (len(r), *a.shape))
        first = self.x[r, :37]
        initial = np.broadcast_to(first[:, None, :], (len(r), len(a), first.shape[1]))
        blocks = [candidate, initial]
        if kind == "link":
            z = compare(t, r)
            blocks.append(z if ix is None else z[:, ix])
        features = np.concatenate(blocks, axis=2)
        if not np.isfinite(features).all():
            raise ValueError("Nonfinite conditional features")
        return features
