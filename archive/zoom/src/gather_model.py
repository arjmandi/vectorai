"""Calibrated source and answer estimates from precomputed word matches."""

import json
from hashlib import sha256
from pathlib import Path

from catboost import CatBoost

from .beacon import require
from .data import CACHE
from .gather import VIEWS, extra, lexical
from .nearby_model import Estimates

HOME = CACHE / "gather"
TARGETS = ("source", "shortfall", "paid")


class View(Estimates):
    def __init__(self, models, y, base, features):
        from .beacon import locate
        from .nearby_model import prob

        self.y = y
        self.n = len(y["question"])
        self.leader = locate(y)
        self.sites, self.shared = extra(y, base, features, models.view)
        self.trees = models.trees
        self.values = {}
        for name, est in self.trees.items():
            if name == "source":
                self.values[name] = prob(est, self.sites).reshape(self.n, 8)
            elif name == "shortfall":
                self.values[name] = prob(est, self.shared)


class Models:
    def __init__(self, view, home=HOME):
        root = Path(home)
        meta = json.loads((root / "models.json").read_bytes())
        require(
            view in VIEWS and set(meta) == {v + "-" + t for v in VIEWS for t in TARGETS},
            "Wrong predictor inventory",
        )
        self.view = view
        self.trees = {}
        for t in TARGETS:
            k = view + "-" + t
            file = root / (k + ".cbm")
            require(meta[k] == sha256(file.read_bytes()).hexdigest(), "Changed model")
            self.trees[t] = CatBoost().load_model(str(file))

    def observe(self, y, streams, features, base=None):
        base = lexical(y, streams) if base is None else base
        return View(self, y, base, features)
