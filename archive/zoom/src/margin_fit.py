"""Frozen predictors of damage. No purchased results enter forecast()."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from catboost import CatBoost

from .beacon import require
from .data import CACHE, OUT
from .margin import MODELS, SIMPLE, TREES
from .nearby_model import prob

HOME = CACHE / "margin"
META = OUT / "margin-models.json"


class Forecast:
    def __init__(self, names=MODELS, home=HOME, meta=META):
        data = json.loads(Path(meta).read_bytes())
        self.keys = tuple(names)
        self.w = {}
        self.trees = {}
        require(
            set(self.keys) <= set(MODELS)
            and len(self.keys) == len(set(self.keys)) > 0
            and set(data["simple"]) == set(SIMPLE)
            and set(data["trees"]) == set(TREES),
            "Unknown forecast",
        )
        for key in self.keys:
            if key in SIMPLE:
                w = np.asarray(data["simple"][key], float)
                require(w.ndim == 1 and w.min() >= 0 and w.sum() <= 1 + 1e-10, "Bad calibration")
                self.w[key] = w
            else:
                view = key.removeprefix("tree_")
                file = Path(home) / (view + ".cbm")
                require(
                    sha256(file.read_bytes()).hexdigest() == data["trees"][view],
                    "Unknown context weights",
                )
                self.trees[key] = CatBoost().load_model(str(file))

    def forecast(self, cuts, sites=None):
        out = {}
        for name in self.keys:
            if name in SIMPLE:
                out[name] = cuts.inputs(name) @ self.w[name]
            else:
                require(sites is not None, "Missing visible observations")
                x = cuts.inputs(name.removeprefix("tree_"), sites)
                row = prob(self.trees[name], x.reshape(-1, x.shape[-1])).reshape(len(x), 3)
                out[name] = np.where(cuts.same, 0.0, row)
            y = out[name]
            require(
                y.shape == cuts.same.shape
                and np.isfinite(y).all()
                and y.min() >= 0
                and y.max() <= 1 + 1e-10
                and (y[cuts.same] == 0.0).all(),
                "Invalid damage",
            )
        return out
