"""Path models observe the same ordinary match scores and ordered ColBERT responses.

All normalizations use one question and its full book. No reference labels are used.
"""

import re

import numpy as np
from scipy.special import softmax

from .connections import Dictionary
from .facet_index import center, moments, source_properties
from .novel_hops import standard

MATCHES = (
    "bm",
    "tfidf",
    "characters",
    "bigrams",
    "stem",
    "chapter",
    "summed",
    "count",
    "rare",
    "raw",
    "dense",
    "late",
    "mixed",
)
WORD = re.compile(r"[^\W_]+", re.UNICODE)


def neighbors(documents, queries, ids, strength):
    """Leave a document out of its own support from recurring words.

    Remove low-frequency terms occurring in only one paragraph. Keep the 40 highest
    mass terms in each of two smooth feedback distributions. No title identifier,
    generation key, answer, memory of past requests or paragraph index feature.
    """
    bag = Dictionary.build(documents)
    inc = bag.count.copy()
    inc.data.fill(1.0)
    df = bag.df
    useful = np.flatnonzero(df >= 2)
    if not len(useful):
        return np.zeros((*ids.shape, 24), dtype=np.float32)
    inc = inc[:, useful]
    freq = (df[useful] / len(documents)).astype("f")
    named = bag.stats[useful, 7]
    word_ix = np.array(list(bag.index))[useful]
    n = len(queries)
    result = []
    for heat in (0.32, 1.0):
        prior = softmax(strength * heat, axis=1)
        prob = np.zeros((n, len(documents)), dtype="f")
        np.put_along_axis(prob, ids, prior, axis=1)
        mass = np.asarray(inc.T @ prob.T).T
        surprise = (mass - freq) / np.sqrt(0.005 + freq)
        power = np.maximum(0, surprise) * (0.2 + named) * np.sqrt(np.minimum(freq * 50, 1))
        batch = []
        for i in range(n):
            key = np.argsort(-power[i], kind="stable")[:40]
            found = set(WORD.findall(queries[i].casefold()))
            query = np.array([s in found for s in word_ix[key]], "f")
            matches = inc[ids[i]][:, key].toarray()
            other = np.maximum(0.0, mass[i, key] - prior[i, :, None] * matches)
            lift = np.maximum(0.0, other - freq[key] * (1 - prior[i, :, None])) / np.sqrt(
                0.005 + freq[key]
            )
            share = other / (1.001 - prior[i, :, None])
            columns = []
            for v in (lift, share * named[key], lift * query, share * (1 - query) * named[key]):
                z = v * matches
                columns.extend([z.max(-1), z.sum(-1), np.square(z).sum(-1)])
            batch.append(np.column_stack(columns))
        result.append(np.stack(batch))
    return np.concatenate(result, axis=-1).astype("f")


def descriptors(docs, questions, scores, tokens, sizes, width=512, count=32):
    """Return addresses, local descriptors and quantized ordered match responses."""
    n, m = len(questions), len(docs)
    if not 1 <= width <= m or not n or tokens.shape != (n, m, count) or len(sizes) != m:
        raise ValueError("Check input dimensions")
    if min(sizes) <= 0 or not np.isfinite(tokens).all() or count < 8:
        raise ValueError("Check positive sizes and finite channels")
    ids = np.argsort(-scores["mixed"], axis=1, kind="stable")[:, :width]
    local = []
    cues = np.array(
        [
            [
                len(s.split()),
                s.casefold().count(" and "),
                s.count(","),
                sum(w.istitle() for w in s.split()),
            ]
            for s in questions
        ],
        "f",
    )
    local.append(np.broadcast_to(np.log1p(cues)[:, None, :], (*ids.shape, cues.shape[1])))
    properties = source_properties(docs)[ids]
    lengths = np.array([len(t.split()) for t in docs], "f")[ids]
    local.extend([np.log1p(lengths)[..., None], np.log1p(properties)])
    for name in MATCHES:
        s = np.asarray(scores[name], "f")
        if s.shape != (n, m) or not np.isfinite(s).all():
            raise ValueError("Check document match signals")
        z = standard(s)
        a = np.take_along_axis(s, ids, axis=1)
        c = np.take_along_axis(z, ids, axis=1)
        local.extend([a[..., None], c[..., None], (c - z.max(1, keepdims=True))[..., None]])
        # Equal responses receive equal rank, even if they occur at many positions.
        rank = np.stack(
            [m - np.searchsorted(np.sort(r), s0, side="right") for r, s0 in zip(s, a, strict=True)]
        )
        local.append(np.log1p(rank)[..., None])
    bins = np.minimum(9, np.floor(np.log2(sizes)).astype(int))
    compact = []
    summary = []
    for i, top in enumerate(ids):
        mat = tokens[i].astype("f")
        raw = mat[top]
        norm = center(mat, bins)[top]
        global_z = standard(mat, axis=0)[top]
        leading = (raw - mat.max(0)) / np.maximum(0.06, mat.std(axis=0))
        channels = np.stack([(raw - 0.5) * 5, norm, global_z, leading], -1)
        compact.append(np.clip(np.round(channels * 10), -127, 127).astype("i1"))
        summary.append(np.column_stack([moments(t) for t in (global_z, norm, leading)]))
    local.append(np.stack(summary))
    mix = np.take_along_axis(standard(scores["mixed"]), ids, axis=1)
    local.append(neighbors(docs, questions, ids, mix))
    x = np.concatenate(local, axis=2).astype("f2")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite descriptors")
    return ids.astype("i"), x, np.stack(compact)
