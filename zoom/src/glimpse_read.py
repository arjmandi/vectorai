"""Observation of request prefixes and an incremental per-book calculation."""

from dataclasses import dataclass

import numpy as np

from .landmarks import terms
from .native import extension
from .portrait import ensure

CAPS = (24, 48, 96, 192, 0)
COLUMNS = 22
LOCATION = 50
WIDTH = 58
DIRECT = ("history", "simple", "bm25", "tfidf")
FAMILIES = ("independent", "counts", "positions", "order")
SELECTORS = (*DIRECT, *FAMILIES)
STAGES = dict(
    independent=(1, COLUMNS), counts=(0, COLUMNS), positions=(0, LOCATION), order=(0, WIDTH)
)
FLOOR = 1e-6


def reader(book, name="order", brute=False):
    mode = STAGES[name][1] if name in FAMILIES else DIRECT.index(name)
    return extension("glimpse").Reader(
        book.length, book.ptr, book.chapter, book.prior, book.data, mode, brute
    )


def keys(index, text):
    return np.fromiter((index[w] for w in terms(text) if w in index), dtype=np.int32)


@dataclass
class Batch:
    items: np.ndarray
    stops: np.ndarray
    sizes: np.ndarray

    @classmethod
    def from_text(cls, index, requests):
        pieces = []
        t = 0
        stops = np.empty((len(requests), len(CAPS)), np.int32)
        sizes = np.empty_like(stops)
        for i, prompt in enumerate(requests):
            words = prompt.split()
            ensure(len(words) > 0)
            a = 0
            for j, cap in enumerate(CAPS):
                b = min(len(words), cap or len(words))
                if b > a:
                    z = keys(index, " ".join(words[a:b]))
                    pieces.append(z)
                    t += len(z)
                stops[i, j] = t
                sizes[i, j] = b
                a = b
        return cls(np.concatenate(pieces), stops, sizes)

    def inputs(self):
        return self.items, self.stops

    def full(self):
        return self.items, self.stops[:, -1:].copy()


def stats(book, requests):
    """No other request, label or future term enters a prefix feature."""
    data = Batch.from_text(book.index, requests)
    features, bill = reader(book).batch(*data.inputs())
    ensure(features.shape == (*data.sizes.shape, book.n, WIDTH) and np.isfinite(features).all())
    ensure(np.all(np.diff(bill, axis=1) >= 0) and np.all(bill[..., 2] >= bill[..., 1]))
    for j in range(len(CAPS) - 1):
        sel = data.sizes[:, j] == data.sizes[:, -1]
        ensure(np.array_equal(features[sel, j], features[sel, -1]))
    return data, features, bill


def centered(x):
    ensure(x.ndim == 3 and x.shape[1] >= 2)
    a = x - x.mean(1, keepdims=True)
    b = a / np.maximum(np.sqrt((a * a).mean(1, keepdims=True)), FLOOR)
    return a, b


def history_compare(book, prompts):
    """A separate sparse product using the previous full-vocabulary weights."""
    import math
    from collections import Counter

    from scipy.sparse import csr_matrix

    d = csr_matrix((book.prior, book.chapter, book.ptr), shape=(len(book.index), book.n))
    n, k, v = [0], [], []
    for s in prompts:
        data = Counter(keys(book.index, s))
        k.extend(data)
        v.extend(1 + math.log(t) for t in data.values())
        n.append(len(k))
    q = csr_matrix((v, k, n), shape=(len(prompts), len(book.index)))
    return (q @ d).toarray()
