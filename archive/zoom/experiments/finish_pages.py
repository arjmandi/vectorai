"""Build the table of permitted sentence windows without using answers or marked sites."""

from time import perf_counter as clock

import numpy as np

from src.finish_attention import Attention
from src.finish_excerpts import Page
from src.finish_field import Field
from src.review_value import law

from .finish_fit import WEIGHTS, bank
from .finish_read import FOLDER, path
from .finish_roster import catalog


def official(j):
    return FOLDER / f"finish-live-{j}.npz"


class Edition:
    def __init__(self, j, device=False):
        a = clock()
        self.j = j
        self.x, self.requests = catalog(j)
        self.bank = bank(j, self.x)
        self.attention = Attention(WEIGHTS)
        with np.load(official(j) if device else path(j)) as v:
            self.ids = v["ids"]
            self.logits = v["logits"]
            self.count = v["counts"]
            self.masks = v["mask"]
        self.initialized = clock() - a
        self.cache = {}

    def positions(self, i, keys):
        index = {k: pos for pos, k in enumerate(self.ids[i].tolist())}
        result = np.array([index[k] for k in keys], "i")
        assert np.array_equal(np.sort(result), np.flatnonzero(self.masks[i, -1]))
        return result

    def prepare(self, i, levels):
        keys = levels[-1]
        if len(set(keys)) != len(keys):
            raise ValueError("Repeated paragraph")
        docs, x, lex, dense = zip(*(self.bank.get(i, k) for k in keys), strict=True)
        z = self.attention.values(np.vstack(x))
        score = np.split(z, np.cumsum([len(a) for a in x])[:-1])
        return Page(keys, docs, levels, score, lex, dense)

    def probability(self, temperature):
        if temperature not in self.cache:
            self.cache[temperature] = law(self.logits, self.count, temperature)
        return self.cache[temperature]

    def objective(self, i, positions, temp, fractional):
        return Field.from_law(self.probability(temp), i, positions, fractional)
