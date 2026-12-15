"""Finite book representation. Dictionary, term impacts, compressed passages and signed codes."""

import re
from collections import Counter

import numpy as np
import zstandard as zstd
from scipy import sparse

WORD = re.compile(r"[\w]+", re.UNICODE)


def terms(x):
    return WORD.findall(x.casefold())


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def top(x, k):
    if k < 1 or not x.shape[1]:
        raise ValueError("Empty ranking")
    idx = np.argpartition(-x, min(k, x.shape[1]) - 1, axis=1)[:, :k]
    val = np.take_along_axis(x, idx, axis=1)
    return np.take_along_axis(idx, np.lexsort((idx, -val), axis=1), axis=1)


def pack(x):
    if x.ndim != 2 or x.shape[1] % 2 or x.shape[1] == 0 or not np.isfinite(x).all():
        raise ValueError("Expected finite vectors of even dimension")
    # Each vector gets its own radius and symmetric signed 4-bit entries.
    scale = (abs(x).max(1, keepdims=True) / 7).clip(min=1e-12)
    values = np.clip(np.rint(x / scale), -7, 7).astype(np.int8)
    return ((values[:, 0::2] + 8) * 16 + (values[:, 1::2] + 8)).astype("u1")


def unpack(p):
    u = np.empty((len(p), p.shape[1] * 2), dtype=np.float32)
    u[:, 0::2] = p // 16
    u[:, 1::2] = p % 16
    return unit(u - 8)


def sparse_terms(texts, vocab=None):
    grow = vocab is None
    if grow:
        vocab = {}
    idx, vals, ptr, lens = [], [], [0], []
    for s in texts:
        toks = terms(s)
        lens.append(len(toks))
        for t, n in Counter(toks).items():
            if grow:
                vocab.setdefault(t, len(vocab))
            if t in vocab:
                idx.append(vocab[t])
                vals.append(n)
        ptr.append(len(idx))
    return (
        sparse.csr_matrix((vals, idx, ptr), shape=(len(texts), len(vocab)), dtype=np.float32),
        vocab,
        np.array(lens, dtype=np.float32),
    )


class BM:
    def __init__(self, docs, k=1.2, b=0.75):
        c, self.vocab, self.length = sparse_terms(docs)
        df = np.bincount(c.indices, minlength=len(self.vocab))
        idf = np.log1p((len(docs) - df + 0.5) / (df + 0.5)).astype("f")
        bonus = k * (1 - b + b * self.length / max(1, self.length.mean()))
        c.data = (k + 1) * c.data / (c.data + np.repeat(bonus, np.diff(c.indptr))) * idf[c.indices]
        self.matrix = c.T.tocsr()

    def score(self, questions):
        tokens, _, _ = sparse_terms(questions, self.vocab)
        return (tokens @ self.matrix).toarray()

    def single(self, q):
        x = np.zeros(len(self.length), "f")
        ptr = self.matrix.indptr
        for word, c in Counter(terms(q)).items():
            i = self.vocab.get(word)
            if i is not None:
                sl = slice(ptr[i], ptr[i + 1])
                x[self.matrix.indices[sl]] += self.matrix.data[sl] * c
        return x


class Pages:
    def __init__(self, docs):
        enc = zstd.ZstdCompressor(level=5)
        self.pages = [enc.compress(t.encode()) for t in docs]
        self.dec = zstd.ZstdDecompressor()

    def __getitem__(self, i):
        return self.dec.decompress(self.pages[i]).decode()


def hybrid(a, b):
    # Scale relative to the background to avoid a document-dependent fusion constant.
    def z(x):
        return (x - x.mean(1, keepdims=True)) / np.maximum(x.std(1, keepdims=True), 0.001)

    return z(a) + 0.72 * z(b)


def features(a, b, lens, q_lens, k=24):
    """Union of high-scoring pages. No reader logits, texts or correctness labels."""
    h = hybrid(a, b)
    idx = top(h, min(k, h.shape[1]))

    def gather(x):
        return np.take_along_axis(x, idx, axis=1)

    arr = [np.log1p(lens[idx]), np.broadcast_to(np.log1p(q_lens[:, None]), idx.shape)]
    for x in [a, b, h]:
        vals = gather(x)
        best = x.max(1, keepdims=True)
        sd = x.std(1, keepdims=True).clip(min=1e-4)
        rel = (vals - x.mean(1, keepdims=True)) / sd
        rank = (-vals).argsort(1, kind="stable").argsort(1, kind="stable")
        other = np.where(rank > 0, best, np.sort(vals, axis=1)[:, -min(2, vals.shape[1]) :][:, :1])
        arr.extend([vals, rel, (vals - best) / sd, (vals - other) / sd, (vals - other), rank])
    return idx, np.stack(arr, axis=2).astype("f")


def sorted_prior(model, features):
    a = features.reshape(-1, features.shape[-1])
    raw = model.predict(a, prediction_type="RawFormulaVal", thread_count=1).reshape(
        features.shape[:-1]
    )
    order = np.argsort(-raw, axis=1, kind="stable")
    return order, np.take_along_axis(raw, order, axis=1)
