"""Reload the exact forecasting ensemble for either description of the same proposal."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from catboost import CatBoost

from .beacon import require
from .conduit_input import WIDTH
from .data import CACHE
from .dividend import LABELS
from .nearby_model import prob

HOME = CACHE / "conduit"


class Forecast:
    def __init__(self, view, root=HOME):
        root = Path(root)
        keys = json.loads((root / "models.json").read_bytes())
        require(
            view in WIDTH and set(keys) == {s + "-" + k for s in WIDTH for k in LABELS},
            "Incomplete quote models",
        )
        self.view = view
        self.trees = {}
        for label in LABELS:
            name = view + "-" + label
            path = root / (name + ".cbm")
            require(sha256(path.read_bytes()).hexdigest() == keys[name], "Unknown forecast")
            model = CatBoost().load_model(str(path))
            require(
                len(model.feature_names_) == WIDTH[view] and model.tree_count_ == 192,
                "Unexpected forecast model size",
            )
            self.trees[label] = model

    def predict(self, x):
        require(x.shape == (len(x), WIDTH[self.view]) and np.isfinite(x).all(), "Bad forecast")
        return {key: prob(m, x) for key, m in self.trees.items()}
