"""Question-conditioned source features and reversible incidence on model token similarities."""

import numpy as np
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer

from .index import BM
from .landmarks import Dictionary, parameters
from .surprise import Chosen


def standard(x, axis=1):
    return (x - x.mean(axis, keepdims=True)) / np.maximum(x.std(axis, keepdims=True), 1e-6)


def rank(x):
    return np.argsort(np.argsort(-x, axis=1, kind="stable"), axis=1, kind="stable")


def mixture(signals):
    # No parameter was estimated on a NovelHopQA request for this candidate set.
    bm, dense, late, words = (signals[k] for k in ("bm", "dense", "late", "tfidf"))
    return standard(bm) + 2 * standard(dense) + 3 * standard(late) + standard(words)


def lexical(docs, questions, forecast):
    d = Dictionary.build(docs)
    design = Chosen(d, forecast(d))
    raw = d.queries(questions)
    log = parameters(d, raw, "log")
    binary = parameters(d, raw, "binary")
    cos = parameters(d, raw, "cosine")
    keys = d.records(d.tfidf)
    length = np.sqrt(np.maximum(np.asarray(keys.power(2).sum(1)).reshape(1, -1), 1e-12))
    qlen = np.sqrt(np.maximum(np.asarray(cos.power(2).sum(1)), 1e-12))
    a = design.weight("lift")
    base = (log @ d.records(a).T).toarray()
    variance = np.bincount(d.doc, a * a * design.q * (1 - design.q), minlength=len(docs))
    mass = np.bincount(
        d.doc, a * a * design.background * (1 - design.background), minlength=len(docs)
    )
    stats = dict(
        bm=BM(docs).score(questions),
        stem=(raw @ d.records(d.bm).T).toarray(),
        tfidf=(cos @ keys.T).toarray() / length / qlen,
        chapter=base / np.maximum(variance, 1e-12) ** 0.5,
        plain=base / np.maximum(mass, 1e-12) ** 0.625,
        count=(binary @ d.records(np.ones(len(a))).T).toarray(),
        summed=(binary @ d.records(d.inverse[d.keys]).T).toarray(),
        rare=(binary @ d.records(d.inverse[d.keys] ** 2).T).toarray(),
        binary=(binary @ d.records(d.bm).T).toarray(),
    )
    for name, options in [
        ("characters", dict(analyzer="char_wb", ngram_range=(3, 5))),
        ("bigrams", dict(analyzer="word", ngram_range=(2, 2))),
    ]:
        vec = TfidfVectorizer(**options, sublinear_tf=True, dtype=np.float32)
        m = vec.fit_transform(docs)
        stats[name] = (vec.transform(questions) @ m.T).toarray()
    return {k: v.astype("f") for k, v in stats.items()}


def refine(similarities, signals, steps=(1, 4, 16), alpha=0.72, scale=0.065):
    """Evolve linear evidence between passage and query coordinates. No source-target edges."""
    v = np.asarray(similarities, "f")
    if v.ndim != 3 or not (np.isfinite(v).all() and 0 <= alpha < 1 and scale > 0):
        raise ValueError("Check token matrix, damping and scale")
    if not all(s >= 1 for s in steps):
        raise ValueError("Check steps")
    u = np.asarray(signals, "f")
    if u.shape[:2] != v.shape[:2] or u.ndim != 3 or not np.isfinite(u).all():
        raise ValueError("Invalid source signals")
    # Positive weights define two conditional kernels, with a reversible product.
    logits = (v - v.max(1, keepdims=True)) / scale
    c = softmax(logits, axis=2)
    d = softmax(logits, axis=1).transpose(0, 2, 1)
    z = u
    for step in range(1, max(steps) + 1):
        transported = c @ (d @ z)
        if step in steps:
            yield transported
        z = (1 - alpha) * u + alpha * transported


def token_support(tokens):
    m = tokens.astype("f")
    centered = standard(m)
    response = softmax((m - m.max(1, keepdims=True)) / 0.06, axis=1)
    out = {}
    for name, x in (("hit", centered), ("ownership", response), ("match", m)):
        y = np.sort(x, axis=-1)[:, :, ::-1]
        for k in (1, 3, 7, 16):
            out[name + str(k)] = y[:, :, :k].mean(-1)
    for k in (0.01, 0.07, 0.2):
        out["within" + str(k)] = np.mean(m >= m.max(1, keepdims=True) - k, axis=-1)
    return out


def features(source, signals, tokens, mode):
    lexical_names = [
        "bm",
        "stem",
        "tfidf",
        "chapter",
        "plain",
        "count",
        "summed",
        "rare",
        "binary",
        "characters",
        "bigrams",
    ]
    methods = lexical_names if mode == "lex" else [*lexical_names, "dense", "raw", "late", "mixed"]
    extra = {} if mode in ("lex", "basic") else token_support(tokens)
    keep = []
    q, d = signals["bm"].shape
    lengths = np.array([len(p.split()) for p in source["docs"]])
    for m in (lengths, lengths / lengths.mean()):
        keep.append(np.broadcast_to(m, (q, d)))
    num = np.array([len(p.split()) for p in source["questions"]])
    keep.append(np.broadcast_to(num[:, None], (q, d)))
    keep.append(
        np.broadcast_to(np.array([s.count(" and ") for s in source["questions"]])[:, None], (q, d))
    )
    for name in [*methods, *extra]:
        x = signals[name] if name in signals else extra[name]
        gap = x - x.max(1, keepdims=True)
        a = standard(x)
        keep.extend([x, gap, a, rank(x)])
        if name in methods:
            keep.extend(
                [
                    np.broadcast_to(x.mean(1, keepdims=True), x.shape),
                    np.broadcast_to(a.max(1, keepdims=True), x.shape),
                ]
            )
    if mode in ("once", "flow", "scrambled"):
        x = np.stack(
            [
                standard(signals[key])
                for key in ("late", "dense", "bm", "chapter", "mixed", "tfidf")
            ],
            axis=-1,
        )
        fields = tokens.astype("f")
        if mode == "scrambled":
            fields = fields[:, ::-1]
        horizon = 1 if mode == "once" else 16
        msg = next(refine(fields, x, (horizon,)))
        for j in range(msg.shape[-1]):
            v = msg[:, :, j]
            keep.extend([v, v - x[:, :, j], standard(v)])
    elif mode not in ("lex", "basic", "local"):
        raise ValueError("Unknown evidence mode")
    a = np.stack(keep, axis=-1).astype("f")
    if not np.isfinite(a).all():
        raise ValueError("Invalid inputs")
    return a
