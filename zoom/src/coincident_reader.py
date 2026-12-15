"""Frozen tree features with a controlled term-occurrence component."""

from dataclasses import dataclass

import numpy as np

from .coincidence import MODES, RATES, columns, positional
from .coincident_text import encode
from .library_search import order, standard, take
from .native import extension
from .quick_book import Compact

FAMILY = ("plain", "gloss", "band", "combined", "context", "together")
GLOSS = {"gloss", "combined", "together"}
BAND = {"band", "combined", "together"}
CONTEXT = {"context", "together"}
METHODS = ("direct", *MODES)
LEVELS = (64, 128, 256, 512)


def mode(model):
    key, method = model.split("_")
    if key not in FAMILY or method not in METHODS:
        raise ValueError(model)
    return key, method


@dataclass
class Panel:
    ids: np.ndarray
    x: np.ndarray
    extra: np.ndarray | None

    def features(self, method):
        if method == "direct":
            return self.x
        return np.vstack([self.x, self.extra[columns(method)]])

    def rank(self, method, tree):
        y = tree.predict(self.features(method).T, prediction_type="RawFormulaVal", thread_count=2)
        return y.reshape(self.ids.shape)

    def choices(self, method, tree, start):
        y = self.rank(method, tree)
        k = order(y, 32)
        return take(self.ids, k).astype("i") + start, take(y, k)


class PositionBook(Compact):
    def __init__(self, source, bank=None, table=None, filters=None, rates=RATES):
        super().__init__(source)
        self.positional = None if bank is None else positional(bank, rates)
        self.gloss = None
        if table is not None:
            self.gloss = extension("quick_book").Dictionary(
                table.indptr, table.indices, table.data, table.shape[1]
            )
        self.filters = filters

    def request(self, questions, q, fast=False):
        return Inputs(self, questions, q, fast)


class Inputs:
    def __init__(self, book, questions, q, fast):
        self.b = book
        self.q = q
        self.qs = questions
        self.fast = fast
        self.query = np.array(
            [
                [
                    len(s.split()),
                    s.lower().count(" and "),
                    s.count(","),
                    sum(t[0].isupper() for t in s.split()[1:]),
                ]
                for s in questions
            ],
            "f",
        )
        self.raw = book.signals(questions, {"sse": q["sse"]}, "static", fast)
        self.norm = {k: standard(b) for k, b in self.raw.items()}
        z = self.norm
        self.base = 4 * (z["bm"] + z["stem"] + z["tfidf"] + 0.35 * z["pair"]) / 3 + 1.5 * z["sse"]
        self.active = None
        self.added = {}

    def dot(self, q, d):
        return q @ d.T if self.fast else np.einsum("nd,md->nm", q, d, optimize=False)

    def channel(self, name):
        if name not in self.added:
            if name == "raw":
                y = self.dot(self.q["raw"], self.b.book.bank["bge"])
            elif name == "gloss":
                v = self.q["gloss"]
                y = self.b.gloss.apply(v.indptr, v.indices, v.data)
            else:
                h = self.b.filters[int(name)]
                y = self.dot(self.dot(self.q["sse"], h), self.b.book.bank["sse"])
            self.added[name] = (y, standard(y))
        return self.added[name]

    def words(self, ids, method, other=None):
        if self.active is None:
            self.active = encode(self.qs, self.b.book.vocab[1])
        operator = self.b.positional if other is None else other
        return operator.read(*self.active, ids, MODES.index(method))

    def panel(self, key, method="full", size=512):
        if key not in FAMILY or method not in METHODS or not 1 <= size <= 512:
            raise ValueError("Check family, method and depth")
        raw = list(self.raw.values())
        norm = list(self.norm.values())
        add = []
        if key in GLOSS:
            add.append(("gloss", 1.5))
        if key in BAND:
            add.extend(((0, 1.0), (1, 1.0)))
        if key in CONTEXT:
            add.append(("raw", 3.5))
        focus = self.base
        for name, weight in add:
            a, z = self.channel(name)
            raw.append(a)
            norm.append(z)
            focus = focus + weight * z
        ids = order(focus, size).astype("i")
        raw.append(focus)
        norm.append(standard(focus))
        x = self.b.build(ids, self.b.book.words, self.query, raw, norm, [], self.b.decay)
        extra = None if method == "direct" else self.words(ids, method)
        return Panel(ids, x, extra)
