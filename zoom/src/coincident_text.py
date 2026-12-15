"""Positions of word types and an optional sparse semantic expansion of the book."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .corroborate import stem
from .index import terms
from .story_signals import STOP


def encode(source, vocab):
    """Save distances in original word units, including stop words and unknown words."""
    rows = []
    sizes = []
    for line in source:
        seq = terms(line)
        sizes.append(len(seq))
        rows.extend(vocab.get(stem(t), -1) if len(t) > 1 else -1 for t in seq)
    return np.r_[0, np.cumsum(sizes)].astype("i"), np.array(rows, "i")


@dataclass
class Words:
    ptr: np.ndarray
    idx: np.ndarray
    weights: np.ndarray

    @classmethod
    def compile(cls, book, docs):
        df = np.diff(book.saved["stem"].indptr)
        if len(docs) != len(book.words) or len(book.vocab[1]) != len(df):
            raise ValueError("A different edition")
        idf = np.log((len(docs) + 1) / (df + 0.5))
        active = np.array([s not in STOP for s in book.vocab[1]]) & (idf >= 0.4)
        weight = np.where(active, np.clip(idf / 4, 0.125, 1.5), 0.0)
        return cls(*encode(docs, book.vocab[1]), weight)

    def save(self, path):
        np.savez(path, ptr=self.ptr, idx=self.idx, w=self.weights)

    @classmethod
    def load(cls, path):
        with np.load(path) as a:
            return cls(a["ptr"], a["idx"], a["w"])


def expanded(model, docs):
    if model.name != "shimmer":
        raise ValueError("Expected sparse lexical model")
    a = model.encode(docs)
    if a.shape != (len(docs), model.vocab) or not np.isfinite(a.data).all():
        raise ValueError("Check expansion")
    v = a.astype("f").T.tocsr()
    v.eliminate_zeros()
    v.sort_indices()
    return v


def read_sparse(path):
    v = sparse.load_npz(path)
    if not sparse.isspmatrix_csr(v):
        raise ValueError("Expected sparse lexical rows")
    return v
