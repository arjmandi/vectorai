"""The earlier frozen local trees with faster postings and feature construction."""

from collections import Counter

import numpy as np

from .library_search import CHANNELS, DENSE, order, standard, take, tokens
from .native import extension


def plan(rows, index):
    ind = []
    weight = []
    ptr = [0]
    for row in rows:
        for t, w in Counter(row).items():
            if t in index:
                ind.append(index[t])
                weight.append(w)
        ptr.append(len(ind))
    return np.array(ptr, "i"), np.array(ind, "i"), np.array(weight, "f")


class Compact:
    def __init__(self, z):
        self.book = z
        native = extension("quick_book")
        self.raw = {
            name: native.Dictionary(a.indptr, a.indices, a.data, a.shape[1])
            for name, a in z.saved.items()
        }
        self.decay = np.array([np.exp(-1 / r) for r in (1, 8, 64)], "d")
        self.build = native.build

    def signals(self, qs, q, style, fast=False):
        if not len(qs) or style not in DENSE:
            raise ValueError("Check local model and question batch")
        parts = list(zip(*(tokens(s) for s in qs), strict=True))
        a, b, c = [plan(row, idx) for row, idx in zip(parts, self.book.vocab, strict=True)]
        binary = b[0], b[1], np.ones_like(b[2])
        log = b[0], b[1], 1 + np.log(b[2])
        steps = (a, b, log, binary, binary, binary, c)
        out = {k: self.raw[k].apply(*r) for k, r in zip(CHANNELS, steps, strict=True)}
        for key in DENSE[style]:
            x = q[key]
            bank = self.book.bank["bge" if key == "raw" else key]
            if x.shape != (len(qs), bank.shape[1]) or not np.isfinite(x).all():
                raise ValueError("Mismatched or nonfinite query")
            out[key] = x @ bank.T if fast else np.einsum("nd,md->nm", x, bank, optimize=False)
        return out

    def lookup(self, questions, q, style="dense", context=True, fast=False, size=512):
        if not 1 <= size <= len(self.book.words):
            raise ValueError("Check number of proposals")
        raw = self.signals(questions, q, style, fast)
        z = {k: standard(v) for k, v in raw.items()}
        strength = z["bm"] + z["stem"] + z["tfidf"] + 0.35 * z["pair"]
        focus = 4 * strength / 3
        if "sse" in z:
            focus = focus + 1.5 * z["sse"]
        if "bge" in z:
            focus = focus + 2 * z["bge"] + 1.5 * z["raw"]
        ids = order(focus, size).astype("i")
        raw["blend"] = focus
        z["blend"] = standard(focus)
        query = np.array(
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
        items = []
        if context:
            items.append(strength)
            if style != "terms":
                items.append(focus)
        a = self.build(
            ids, self.book.words, query, list(raw.values()), list(z.values()), items, self.decay
        )
        return ids, a.T

    def predict(
        self, questions, q, model, origin, style="dense", context=True, fast=False, threads=2
    ):
        ids, x = self.lookup(questions, q, style, context, fast)
        y = model.predict(x, prediction_type="RawFormulaVal", thread_count=threads).reshape(
            ids.shape
        )
        seq = order(y, 32)
        return take(ids, seq).astype("i") + origin, take(y, seq)
