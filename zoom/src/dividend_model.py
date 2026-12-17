"""Frozen predictors and an allowlisted one-quotation observation."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from catboost import CatBoost

from .beacon import require
from .data import CACHE
from .dividend import LABELS, QUOTES, One, loss
from .nearby_model import prob

HOME = CACHE / "dividend"


class Forecast:
    def __init__(self, quote, home=HOME):
        root = Path(home)
        meta = json.loads((root / "models.json").read_bytes())
        require(
            quote in QUOTES and set(meta) == {q + "-" + label for q in QUOTES for label in LABELS},
            "Unexpected quotation predictor inventory",
        )
        self.quote = quote
        self.trees = {}
        for tag in LABELS:
            k = quote + "-" + tag
            file = root / (k + ".cbm")
            require(sha256(file.read_bytes()).hexdigest() == meta[k], "Changed regression")
            self.trees[tag] = CatBoost().load_model(str(file))

    def predict(self, x, rule=None):
        keys = (
            LABELS if rule is None else (rule,) if rule in ("short", "gain") else ("gain", "harm")
        )
        predictions = {k: prob(self.trees[k], x) for k in keys}
        return predictions if rule is None else loss(predictions, rule)


class Quotes:
    """Replay one read at the requested rank. Keep raw proposals away from the policy."""

    def __init__(self, y, ids, store):
        self.lengths = y["lengths"]
        require(
            ids.shape == self.lengths.shape
            and np.array_equal(store["ids"], ids)
            and np.array_equal(store["main"], y["head"]),
            "Changed token bank",
        )
        self._data = {s: store[s] for s in QUOTES}
        require(
            all(v.shape == y["head"].shape for v in self._data.values()), "Unexpected candidates"
        )

    def access(self, name):
        require(name in QUOTES, "Unknown reader")
        return One(self.lengths, lambda i, j: self._data[name][i, j])
