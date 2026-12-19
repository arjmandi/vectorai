"""Features for forecasting support counts and the location of another relevant sentence."""

import numpy as np

from .checklist_multi import STOP, features, tokens


def top_signals(p, a, r):
    idx = np.argsort(-p, axis=0, kind="stable")[:r]
    return np.take_along_axis(a, idx, axis=0).T


def count_features(req, scores, dense, cross):
    """The question count here is predicted without any rationale-length information."""
    n, d = req.shape
    cost = np.broadcast_to(req.cost[:, None], req.shape)
    tokens_q = [tokens(t) for t in req.questions]
    features_ = [
        np.full(d, n),
        np.full(d, cost[:, 0].sum()),
        scores.sum(0),
        (scores * cost).sum(0),
        (scores * (1 - scores)).sum(0),
        np.sum(scores > 0.5, 0),
        np.array([len(q) for q in tokens_q]),
        np.array([len(set(q) - STOP) for q in tokens_q]),
        *[
            np.array([word in q for q in tokens_q])
            for word in ("and", "why", "how", "both", "when", "what", "who", "where", "after")
        ],
    ]
    for a in (scores, dense, cross, cost):
        ordered = top_signals(scores, a, 6)
        values = np.pad(ordered, ((0, 0), (0, 6 - ordered.shape[1])), constant_values=-1)
        features_.extend(values.T)
        features_.extend([a.mean(0), a.std(0)])
    return np.column_stack(features_).astype("f")


def vocab(req):
    words = [set(tokens(s)) - STOP for s in req.parts]
    ask = [set(tokens(s)) - STOP for s in req.questions]
    names = {w: i for i, w in enumerate(sorted(set().union(*words, *ask)))}
    result = np.zeros((len(words) + len(ask), len(names)), "f")
    for j, items in enumerate(words + ask):
        for w in items:
            result[j, names[w]] = 1
    return result[: len(words)], result[len(words) :]


class PartnerFeatures:
    def __init__(self, req, p, neural):
        self.features, dense = features(req, *neural)
        self.count = count_features(req, p, dense, neural[-1])
        self.p = p
        a, b = vocab(req)
        weights = np.log((len(a) + 1) / (1 + a.sum(0))) + 0.1
        self.common = a @ a.T
        self.shared = (a * weights) @ a.T
        self.dense = neural[0] @ neural[0].T
        self.nwords = a.sum(1)
        self.residual = a @ np.maximum(b[:, None, :] - a[None], 0).transpose(0, 2, 1)
        self.asked = a @ b.T
        self.rank = (p[None] > p[:, None]).sum(1)

    def inputs(self, i, j, q):
        if np.any(i == j):
            raise ValueError("A partner must be a different sentence")
        a, b = self.p[i, q], self.p[j, q]
        direct = np.column_stack(
            [
                a,
                b,
                a * b,
                a - b,
                self.rank[i, q],
                self.rank[j, q],
                i - j,
                np.abs(i - j),
                np.abs(i - j) / len(self.p),
                self.dense[i, j],
                self.common[i, j],
                self.shared[i, j],
                self.common[i, j] / np.maximum(1, self.nwords[i]),
                self.common[i, j] / np.maximum(1, self.nwords[j]),
                self.residual[q, j, i],
                self.residual[q, i, j],
                self.asked[i, q] + self.residual[q, j, i],
                self.asked[i, q] - self.residual[q, i, j],
            ]
        ).astype("f")
        return np.hstack([direct, self.features[i, q], self.features[j, q]])

    def examples(self, truth):
        m = truth.marked(len(self.p))
        total = m.sum(0)
        if total.min() < 2:
            raise ValueError("Partner fitting requires at least two true sentences")
        q, i, j = np.nonzero(m.T[:, :, None] & ~np.eye(len(self.p), dtype=bool)[None])
        return self.inputs(i, j, q), m[j, q] / (total[q] - 1), 1.0 / total[q]

    def rates(self, predictor):
        n, d = self.p.shape
        mask = np.broadcast_to(~np.eye(n, dtype=bool), (d, n, n))
        q, i, j = np.nonzero(mask)
        out = np.zeros((d, n, n))
        out[q, i, j] = predictor(self.inputs(i, j, q)).clip(1e-8, 1 - 1e-8)
        out /= out.sum(-1, keepdims=True)
        return out
