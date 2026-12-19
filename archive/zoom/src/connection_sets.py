"""Symmetric pair descriptors. Only one question and the unannotated source are visible."""

import numpy as np
from scipy.special import softmax

from .connections import Dictionary, words
from .novel_hops import standard


def endpoints(x, left, right):
    a = x[:, left]
    b = x[:, right]
    return np.minimum(a, b), np.maximum(a, b)


def lexical(d, idx, tokens, topics, weights):
    """Common content terms and potential bridges, both inside and outside the question."""
    select = d.count[idx]
    active = np.unique(select.indices)
    values = select[:, active].toarray()
    has = (values > 0).astype("f")
    rare = np.log((d.count.shape[0] + 1) / (d.df[active] + 0.5)).astype("f")
    named = d.stats[active, 7]
    outside = ~np.isin(active, tokens)
    posterior = np.zeros(len(d.index), "f")
    posterior[topics] = softmax(weights)
    mass = posterior[active]
    n = len(idx)
    scalars = (
        np.ones(len(active)),
        rare,
        rare**2,
        rare**4,
        named,
        named * rare,
        outside,
        outside * rare,
        outside * rare**3,
        outside * named * rare,
        mass,
        mass * outside,
    )
    result = []
    for j, w in enumerate(scalars):
        m = (has * w.astype("f")) @ has.T
        result.append(m)
        if j in (0, 1, 7, 10):
            width = np.diag(m)
            result.extend(
                [
                    m / (np.sqrt(width[:, None] * width[None, :]) + 1.0e-6),
                    m / (np.minimum(width[:, None], width[None, :]) + 1.0e-6),
                ]
            )
    # Shared request cues and the amount that only one member explains.
    for q in (has[:, ~outside], has[:, ~outside] * rare[None, ~outside]):
        q = q.astype("f")
        shared = q @ q.T
        width = np.diag(shared)
        total = width[:, None] + width[None, :] - 2 * shared
        result.extend([shared, total, np.minimum(width[:, None], width[None, :]) - shared])
    out = np.stack(result, -1)
    assert out.shape[:2] == (n, n)
    return out


def agreement(u, v):
    """Evidence for the same query cues versus complementary coverage of different cues."""
    low = np.minimum(u, v)
    high = np.maximum(u, v)
    diff = abs(u - v)
    return [
        low.mean(-1),
        high.mean(-1),
        np.minimum(u.mean(-1), v.mean(-1)) - low.mean(-1),
        low.max(-1),
        high.min(-1),
        high.max(-1),
        diff.max(-1),
        np.mean(u * v, axis=-1),
        (high > 1.0).mean(-1),
        (low > 1.0).mean(-1),
    ]


def pair_inputs(source, x, ids, score, topic, tokens, dense, tkeys, weights, chunk=8):
    n, m = ids.shape
    if not (
        score.shape == (n, m) and tokens.shape[:2] == ids.shape and topic.shape[:2] == ids.shape
    ):
        raise ValueError("Check pair alignments")
    left, right = np.triu_indices(m, 1)
    rows = np.arange(n)
    num = np.array([len(q.split()) for q in source["questions"]])
    conjunct = np.array([q.count(" and ") for q in source["questions"]])
    d = Dictionary.build(source["docs"])
    lengths = np.array([len(q.split()) for q in source["docs"]])[ids]
    terms = [
        score,
        standard(score),
        score - score.max(1, keepdims=True),
        lengths,
        topic[:, :, 0],
        topic[:, :, 9],
        topic[:, :, 11],
        topic[:, :, 13],
    ]
    for key in ("mixed", "late", "dense", "bm", "tfidf"):
        z = np.take_along_axis(x[key], ids, axis=1)
        terms.extend([z, standard(z)])
    features = [v for t in terms for v in endpoints(t, left, right)]
    for v in (num, conjunct, score.max(1), score.std(1), score.mean(1), weights[:, 0]):
        features.append(np.broadcast_to(v[:, None], features[0].shape))
    basic = np.stack(features, -1).astype("f")
    size = basic.shape[-1]
    result = []
    for lo in range(0, n, chunk):
        take = rows[lo : lo + chunk]
        extra = []
        vectors = dense[ids[take]]
        extra.append((vectors @ vectors.transpose(0, 2, 1))[:, left, right])
        u = tokens[take].astype("f")
        for a in (u, standard(u)):
            extra += agreement(a[:, left], a[:, right])
        overlap = []
        for i in take:
            seen = [
                d.index[w.casefold()]
                for w in words(source["questions"][i])
                if w.casefold() in d.index
            ]
            graph = lexical(d, ids[i], seen, tkeys[i], weights[i])
            overlap.append(graph[left, right])
        result.append(
            np.concatenate(
                [basic[take], np.stack(extra, -1).astype("f"), np.stack(overlap)], axis=2
            )
        )
    arr = np.vstack(result).astype("f")
    assert np.isfinite(arr).all()
    return arr, size
