"""Inputs for a cheap first reviewer. The evaluation labels never enter nomination."""

import numpy as np
from tokenizers import Tokenizer

from src.data import CACHE
from src.race import negatives, nominees

from .fragment_design import cache
from .fragment_fit import prediction
from .hop_data import titles
from .volume_data import BASE, full, gold

HOME = BASE / "race"
LIMIT = 384


class Volume:
    def __init__(self, j):
        self.j = j
        self.x = full(j)
        with np.load(cache(j)) as v:
            self.ids = v["ids"]
        self.prior = np.load(prediction("full", j))
        self.sel = nominees(self.prior)
        self.n = len(self.ids)
        assert self.ids.shape == (self.n, 512) and self.prior.shape == self.ids.shape
        self.selected = np.take_along_axis(self.ids, self.sel, axis=1)
        self.words = np.array([len(t.split()) for t in self.x["docs"]], "i")
        assert self.words.min() >= 1 and (np.diff(np.sort(self.ids, axis=1), axis=1) > 0).all()

    def examples(self, rng):
        if self.j not in titles("train"):
            raise ValueError("Not a fitting title")
        meta = gold(self.j)
        for i, answer in enumerate(meta["target"]):
            address = [meta["aligned"][k] for k in answer]
            if not all(len(a) == 1 for a in address):
                continue
            doc = np.array([a[0] for a in address], "i")
            assert 1 <= len(doc) <= 4 and len(set(doc)) == len(doc)
            pos = np.isin(self.ids[i], doc)
            neg = self.ids[i, negatives(self.prior[i], pos, rng)]
            group = np.concatenate([doc, neg])
            assert len(np.unique(group)) == len(group)
            pairs = [(self.x["questions"][i], self.x["docs"][j]) for j in group]
            yield pairs, self.words[group], len(doc), len(doc) - int(pos.sum()), i

    def pairs(self, width=96):
        return [
            (q, self.x["docs"][i])
            for q, row in zip(self.x["questions"], self.selected[:, :width], strict=True)
            for i in row
        ]


def tokenizer():
    t = Tokenizer.from_file(str(CACHE / "ettin" / "tokenizer.json"))
    t.no_padding()
    t.enable_truncation(max_length=LIMIT)
    return t


def encode(t, pairs):
    return [np.array(x.ids, "i") for x in t.encode_batch(pairs)]


def fill(rows):
    pad = 50283
    a = np.full((len(rows), max(map(len, rows))), pad, dtype="i8")
    for i, r in enumerate(rows):
        a[i, : len(r)] = r
    return a
