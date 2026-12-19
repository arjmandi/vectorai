"""Directed co-support signals using a single question's purchased local responses."""

from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

from .connections import Dictionary, words


@dataclass
class Relation:
    vocab: dict
    matrix: object
    weights: tuple

    @classmethod
    def from_text(cls, docs):
        d = Dictionary.build(docs)
        binary = d.count.copy()
        binary.data[:] = 1.0
        df = d.df / len(docs)
        idf = -np.log(df)
        named = d.stats[:, 7]
        weights = (np.ones(len(df)), idf**2, named, named * df**0.5, named * idf, df)
        return cls(d.index, binary, tuple(x.astype("f") for x in weights))

    def links(self, ids, root, question):
        mat = self.matrix[ids]
        w = np.zeros(len(self.vocab), "f")
        q = {t.casefold() for t in words(question)}
        w[[self.vocab[t] for t in q if t in self.vocab]] = 1
        weights = [
            *self.weights,
            w,
            w * self.weights[1],
            (1 - w) * self.weights[2],
            (1 - w) * self.weights[1],
        ]
        a = mat[root]
        rev = mat.T
        out = []
        strength = np.diff(mat.indptr) + 1
        for k, r in enumerate(weights):
            weighted = a.copy()
            weighted.data *= r[a.indices]
            h = (weighted @ rev).toarray()
            out.append(h)
            if k in (0, 1, 2, 6, 9):
                out.extend(
                    [h / (strength[None, :] * strength[root, None]) ** 0.5, h / strength[None, :]]
                )
        return out


def covers(channels, root):
    u = channels.astype("f") * 0.1
    a = u[root]
    b = u
    ans = []
    for j in (0, 1, 2, 3):
        q = a[:, None, :, j]
        d = b[None, :, :, j]
        diff = d - q
        best = np.maximum(q, d)
        peak = np.maximum(0, diff)
        # Query terms newly explained in the candidate or left unexplained by both.
        ans.extend(
            [
                best.mean(2),
                np.minimum(q, d).mean(2),
                np.mean(peak > 0, 2),
                peak.max(2),
                peak.mean(2),
                np.square(peak).mean(2),
                best.min(2),
            ]
        )
        if j == 2:
            high = np.maximum(0, d - 1.0)
            good = np.maximum(0, q - 1.0)
            ans.extend([(good * high).mean(2), np.maximum(0, high - good).mean(2)])
            cur = np.cumsum(diff, axis=2)
            ans.extend(
                [
                    np.max(cur, 2) - cur[:, :, -1],
                    np.min(cur, 2),
                    np.maximum(cur.max(2), -cur.min(2)),
                ]
            )
    return ans


def themes(mask, logits, df, root):
    z = mask.astype("f")
    lead = z[root]
    ans = []
    freq = np.maximum(1.0, df)
    for r in (0.25, 1.0):
        w = softmax(r * logits).astype("f")
        a = (lead * w) @ z.T
        one = lead @ w
        two = z @ w
        ans.extend(
            [
                a,
                a / (one[:, None] + 0.01),
                a / (two[None, :] + 0.01),
                (lead * (w / freq)) @ z.T,
                one[:, None] + two[None, :] - 2 * a,
            ]
        )
    for stop in (1, 3, 8, 32):
        ans.append(lead[:, :stop] @ z[:, :stop].T)
    return ans


@dataclass
class Request:
    ids: np.ndarray
    x: np.ndarray
    local: np.ndarray
    cost: np.ndarray
    vec: np.ndarray
    q: np.ndarray
    cc: np.ndarray
    topics: np.ndarray
    mask: np.ndarray
    weights: np.ndarray
    df: np.ndarray
    text: str
    bank: Relation

    def nodes(self):
        sim = self.vec @ self.q
        m = len(self.x)
        signal = self.local[:, 26:78:4]
        if signal.shape != (m, 13) or np.any(np.diff(self.x) > 0):
            raise ValueError("Check input order")
        extra = np.column_stack(
            [self.x, self.x - self.x[0], np.arange(m), self.cost, sim, self.local[:, :5]]
        )
        return np.column_stack([extra, signal, self.topics[:, [0, 1, 2, 4, 5, 9, 13, 16]]]).astype(
            "f"
        )

    def design(self, root):
        r = np.asarray(root)
        n = len(self.x)
        if r.ndim != 1 or not len(r) or min(r) < 0 or max(r) >= n or r.dtype.kind not in "iu":
            raise ValueError("Invalid pivot ranks")
        x = self.nodes()
        base = np.broadcast_to(x, (len(r), *x.shape))
        first = np.broadcast_to(x[r, None], base.shape)
        d = self.vec[r] @ self.vec.T
        off = self.ids[r, None] - self.ids[None, :]
        strength = self.vec @ self.q
        pair = [
            d,
            np.abs(off),
            np.sign(off),
            d - strength[None, :],
            d - strength[r, None],
            self.cost[r, None] / self.cost[None, :],
            self.x[r, None] - self.x[None, :],
            self.x[r, None] + self.x[None, :],
        ]
        pair.extend(themes(self.mask, self.weights, self.df, r))
        pair.extend(self.bank.links(self.ids, r, self.text))
        a = np.stack(pair, axis=-1).astype("f")
        b = np.stack(covers(self.cc, r), axis=-1).astype("f")
        return base, first, a, b


def pack(features, mode):
    width = {"unary": 1, "given": 2, "link": 3, "all": 4}.get(mode)
    if not width:
        raise ValueError("No such pivot model")
    x = np.concatenate(features[:width], axis=-1)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite features")
    return x
