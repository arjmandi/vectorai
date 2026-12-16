"""Separate pre- and post-inspection estimates using only the purchased cells."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from catboost import CatBoost

from .beacon import locate, require
from .chime_fit import paid_features
from .data import CACHE
from .nearby import KINDS, VIEWS, design

HOME = CACHE / "nearby"
TARGETS = ("source", "shortfall", "repair", "paid")


def identity(view, target):
    require(view in VIEWS and target in TARGETS, "Unknown model")
    if target in ("repair", "paid") and view == "large":
        view = "small"
    return view + "-" + target


def prob(model, x):
    y = model.predict(x, prediction_type="Probability", thread_count=1)
    require(
        y.shape == (len(x), 2) and np.isfinite(y).all() and (y > 0).all() and (y < 1).all(),
        "Invalid estimate",
    )
    return y[:, 1]


class Models:
    def __init__(self, view, targets=TARGETS, home=HOME):
        root = Path(home)
        meta = json.loads((root / "models.json").read_bytes())
        expected = {identity(v, t) for v in VIEWS for t in TARGETS}
        require(
            view in VIEWS and set(meta["hashes"]) == expected and set(targets) <= set(TARGETS),
            "Changed model list",
        )
        self.view = view
        self.trees = {}
        for target in targets:
            key = identity(view, target)
            file = root / (key + ".cbm")
            require(
                sha256(file.read_bytes()).hexdigest() == meta["hashes"][key], "Changed predictor"
            )
            self.trees[target] = CatBoost().load_model(str(file))

    def observe(self, y, streams=None):
        words = streams.features(y, self.view) if self.view in KINDS else None
        return Estimates(self, y, words)


class Estimates:
    def __init__(self, models, y, words):
        self.y = y
        self.n = len(y["question"])
        self.leader = locate(y)
        require((models.view in KINDS) == (words is not None), "Changed observations")
        self.sites, self.shared = design(y, words)
        self.trees = models.trees
        self.values = {}
        for k, m in self.trees.items():
            if k == "source":
                self.values[k] = prob(m, self.sites).reshape(self.n, 8)
            elif k != "paid":
                self.values[k] = prob(m, self.shared)

    def after(self, i, j, observation):
        require(
            i.ndim == 1
            and i.shape == j.shape == (len(observation),)
            and i.dtype.kind in "iu"
            and j.dtype.kind in "iu"
            and np.all((0 <= i) & (i < self.n))
            and np.all((0 <= j) & (j < 8)),
            "Invalid paid addresses",
        )
        x = paid_features(self.y, self.sites, i, j, observation)
        return prob(self.trees["paid"], x)
