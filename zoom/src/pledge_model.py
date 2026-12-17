"""First-stage quotes, bounds and their separate costs."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter as clock

import numpy as np
from catboost import CatBoost

from .beacon import require
from .nearby_model import prob
from .pledge import KINDS, Envelope, dispatch, lower, opportunity


def tree_limits(model):
    with TemporaryDirectory() as name:
        f = Path(name) / "trees.json"
        model.save_model(str(f), format="json")
        return Envelope.load(json.loads(f.read_bytes()))


class Prices:
    def __init__(self, models, root):
        self.prior = {k: CatBoost().load_model(str(root / (k + ".cbm"))) for k in KINDS[:2]}
        self.models = models
        self.trees = {k: models["equilibrium"].trees[k] for k in ("gain", "harm")}
        self.bounds = {k: tree_limits(t) for k, t in self.trees.items()}

    def intervals(self, fake):
        limits = {}
        for k, t in self.trees.items():
            idx = t.calc_leaf_indexes(fake, thread_count=1)
            limits[k] = self.bounds[k].range(idx)
        return lower(limits["gain"][0], limits["harm"][1]), lower(
            limits["gain"][1], limits["harm"][0]
        )

    def plan(self, offer):
        values = {}
        elapsed = {}
        for k, model in self.prior.items():
            start = clock()
            values[k] = prob(model, offer.x)
            elapsed[k] = clock() - start
        start = clock()
        paid = self.models["main"].predict(offer.placeholder, "hybrid")
        values["direct"] = opportunity(offer.a + offer.b * paid, offer.threshold)
        elapsed["direct"] = clock() - start
        start = clock()
        low, high = self.intervals(offer.placeholder)
        lo, hi = offer.a + offer.b * low, offer.a + offer.b * high
        certain = (lo > offer.threshold + 1e-10) & offer.available
        elapsed["bound"] = clock() - start
        require(np.isfinite(lo + hi).all() and (hi >= lo).all(), "Bad bounds")
        return dispatch(offer.available, values, certain), values, (lo, hi), elapsed
