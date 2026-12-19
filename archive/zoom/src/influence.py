"""Low-rank passage communication at fixed prices, with every self path removed."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, softmax

from .connections import Dictionary, words

SIZE = 48
ALPHA = 0.85
SYSTEMS = ("paid", "local", "one", "field", "broken")
VARIANTS = SYSTEMS[1:]
CHANNELS = 9
WIDTH = 20


def normalize(a):
    x = np.asarray(a, dtype=np.float64)
    if x.ndim != 2 or not x.shape[0] or np.any(x < 0) or not np.isfinite(x).all():
        raise ValueError("Check incidence")
    left = x.sum(1)
    right = x.sum(0)
    return x / np.sqrt(np.where(left > 0, left, 1)[:, None] * np.where(right > 0, right, 1))


def exchange(b, alpha):
    """Only store the narrow left and right factors and diagonal of the response."""
    if b.ndim != 2 or b.dtype != np.float64 or not 0 <= alpha < 1 or not np.isfinite(b).all():
        raise ValueError("Check normalization and damping")
    gram = b.T @ b
    response = np.linalg.solve(np.eye(len(gram)) - alpha * gram, b.T).T if alpha else b
    left = (1 - alpha) * response
    diagonal = np.einsum("ij,ij->i", left, b)
    return left, diagonal


def transmit(b, factors, h, active):
    """Evaluate the off-diagonal map without an address-by-address matrix."""
    if (
        h.ndim != 2
        or len(active) != len(h)
        or active.ndim != 1
        or active.dtype.kind not in "ui"
        or np.any((active < 0) | (active >= len(b)))
        or len(np.unique(active)) != len(active)
        or not np.isfinite(h).all()
    ):
        raise ValueError("Each observation must have a distinct sender")
    left, diag = factors
    if left.shape != b.shape or diag.shape != (len(b),):
        raise ValueError("Wrong factors")
    y = left @ (b[active].T @ h)
    y[active] -= diag[active, None] * h
    return y


def dense(b, h, alpha):
    """Direct solve of the 512-dimensional problem, for independent checks only."""
    p = b @ b.T
    z = np.linalg.solve(np.eye(len(p)) - alpha * p, (1 - alpha) * p)
    np.fill_diagonal(z, 0)
    return z @ h


def input_channels(logit, role, z):
    if (
        z.ndim != 1
        or logit.shape != z.shape
        or role.shape != (len(z), 4)
        or not np.isfinite(logit + z).all()
        or not np.isfinite(role).all()
    ):
        raise ValueError("Check paid inputs")
    positive = expit((z - 7) * 0.9)
    negative = expit((2 - z) * 0.9)
    confidence = expit(logit + 3)
    v = softmax(1.5 * role.astype(float), axis=1)
    return np.column_stack(
        [
            np.ones(len(z)),
            positive,
            negative,
            confidence * positive,
            positive**2,
            v * positive[:, None],
        ]
    )


def signals(passed, role):
    if (
        passed.ndim != 2
        or passed.shape[1] != CHANNELS
        or role.shape != (len(passed), 4)
        or not np.isfinite(passed).all()
        or passed.min() < -1e-10
    ):
        raise ValueError("Negative influence")
    v = np.maximum(passed, 0)
    conditional = v[:, 1:5] / (0.001 + v[:, [0]])
    received = v[:, 5:]
    spread = received / (0.001 + received.sum(1, keepdims=True))
    own = softmax(1.5 * role.astype(float), axis=1)
    common = np.sum(own * spread, axis=1)
    left = np.max(own - spread, axis=1)
    return np.column_stack([v, conditional, spread, common, left, np.max(spread, axis=1)]).astype(
        "f"
    )


@dataclass
class Graph:
    b: np.ndarray
    cheap: np.ndarray

    def transfers(self, s, role, active, z, kinds=("one", "field", "broken")):
        if not len(kinds) or not set(kinds) <= set(SYSTEMS[2:]) or len(set(kinds)) != len(kinds):
            raise ValueError("Check path law")
        result = {}
        for alpha in (0.0, ALPHA):
            selected = [key for key in kinds if (key == "one") == (alpha == 0.0)]
            if not selected:
                continue
            factors = exchange(self.b, alpha)
            for key in selected:
                replies = z.astype(float)
                if key == "broken":
                    replies = np.roll(replies, len(active) // 2)
                h = input_channels(s[active], role[active], replies)
                passed = transmit(self.b, factors, h, active)
                result[key] = signals(passed, role)
        return result


class Index:
    """The graph is constructed without any review, selected answer or title code."""

    def __init__(self, documents):
        self.items = Dictionary.build(documents)

    def graph(self, q, ids, s):
        d = self.items
        if (
            ids.ndim != 1
            or ids.dtype.kind not in "ui"
            or len(ids) != len(np.unique(ids))
            or len(ids) < 2
            or min(ids) < 0
            or max(ids) >= d.count.shape[0]
            or ids.shape != s.shape
            or not np.isfinite(s).all()
        ):
            raise ValueError("Check proposal addresses")
        data = d.count[ids]
        head = np.argsort(-s, kind="stable")[:96]
        p = data[head].copy()
        p.data[:] = 1.0
        occurrence = np.bincount(p.indices, minlength=d.count.shape[1])
        valid = np.flatnonzero(occurrence >= 2)
        if not len(valid):
            return Graph(np.empty((len(ids), 0), "d"), np.zeros((len(ids), 10), "f"))
        stats = d.stats[valid].astype(float)
        in_query = np.zeros(d.count.shape[1])
        for token in words(q):
            key = d.index.get(token.casefold())
            if key is not None:
                in_query[key] = 1
        mention = in_query[valid]
        freq = stats[:, 1]
        capital = stats[:, 7]
        z = softmax(0.45 * s[head])
        support = np.ravel(p.T @ z)[valid]
        focus = (support + 0.006) / (freq + 0.01)
        priority = np.log(support + 0.006) + 0.45 * np.log(focus) + capital + 1.6 * mention
        take = np.argsort(-priority, kind="stable")[:SIZE]
        word = valid[take]
        a = data[:, word].toarray().astype(float)
        strength = (a > 0).astype(float)
        local = np.column_stack(
            [
                strength.sum(1),
                np.log1p(a.sum(1)),
                strength @ mention[take],
                strength @ capital[take],
                strength @ support[take],
                strength @ freq[take],
                (strength * focus[take]).max(1),
                (strength * mention[take] * support[take]).max(1),
                (strength * support[take]).max(1),
                (strength * capital[take] * support[take]).max(1),
            ]
        )
        mass = np.exp(0.6 * (priority[take] - priority[take[0]]))
        incidence = np.sqrt(np.minimum(a, 4)) * mass[None, :]
        return Graph(normalize(incidence), local.astype("f"))
