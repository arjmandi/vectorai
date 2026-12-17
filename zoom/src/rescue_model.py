"""Sealed classifiers using only retrieval, content and the individual paid response."""

import json
from hashlib import sha256
from pathlib import Path

from catboost import CatBoost

from .beacon import require
from .data import CACHE
from .nearby_model import prob
from .rescue import TARGETS, VIEWS, responses, sites

HOME = CACHE / "rescue"


class View:
    def __init__(self, models, y, bag, features):
        self.y = y
        self.n = len(y["question"])
        self.x = sites(y, bag, features, models.view)
        self.trees = models.trees
        self.source = prob(self.trees["source"], self.x).reshape(self.n, 8)

    def after(self, i, j, packet):
        return prob(self.trees["paid"], responses(self.x, i, j, packet))


class Models:
    def __init__(self, view, home=HOME):
        root = Path(home)
        meta = json.loads((root / "models.json").read_text())
        require(
            view in VIEWS and set(meta) == {v + "-" + t for v in VIEWS for t in TARGETS},
            "Unknown estimates",
        )
        self.view = view
        self.trees = {}
        for t in TARGETS:
            k = view + "-" + t
            file = root / (k + ".cbm")
            require(meta[k] == sha256(file.read_bytes()).hexdigest(), "Altered predictor")
            self.trees[t] = CatBoost().load_model(str(file))

    def observe(self, y, bag, features):
        return View(self, y, bag, features)
