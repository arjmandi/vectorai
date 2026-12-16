"""Training side and a separate predictor with no access to answers."""

import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor

from .beacon import agreement, locate, observation, outcomes, picks, require
from .beacon_field import estimate, predictors
from .data import CACHE

MODELS = ("winner", "source", "same", "loss")
HOME = CACHE / "beacon" / "models"


def name(key, folder):
    require(key in MODELS, "Unsupported estimate")
    return Path(folder) / (key + ".cbm")


def kind(key):
    return CatBoostRegressor if key == "loss" else CatBoostClassifier


def fit(y, raw, scores, source, article, folder=HOME, rounds=192):
    if not 1 <= rounds <= 192:
        raise ValueError("Check number of trees")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    pointer = locate(y)
    sites, features = predictors(y)
    winner = picks(y, raw)[:, -1]
    matches = agreement(y, raw)[:, 0]
    active = winner == pointer
    require(not np.any(matches & ~active), "Impossible exact match")
    targets = outcomes(y, raw, scores, source, article)
    delta = targets.differences()[:, :-1].reshape(len(y["question"]), -1)
    scale = np.maximum(1e-6, delta.std(axis=0))
    table = {
        "winner": (sites, (winner[:, None] == np.arange(8)).ravel().astype(int)),
        "source": (sites, source.ravel().astype(int)),
        "same": (features[active], matches[active].astype(int)),
        "loss": (features, delta / scale),
    }
    meta = dict(size=len(pointer), scale=scale.tolist(), models={})
    log = []
    for i, k in enumerate(MODELS):
        x, z = table[k]
        require(
            len(x) == len(z) and np.isfinite(z).all() and (k == "loss" or 0 < z.mean() < 1),
            "Unusable targets",
        )
        t0 = perf_counter()
        tree = kind(k)(
            iterations=rounds,
            depth=5,
            learning_rate=0.08,
            l2_leaf_reg=4,
            border_count=64,
            loss_function="MultiRMSE" if k == "loss" else "Logloss",
            random_seed=201379 + i,
            thread_count=1,
            verbose=False,
            allow_writing_files=False,
        )
        tree.fit(x, z)
        seconds = perf_counter() - t0
        file = name(k, folder)
        tree.save_model(str(file))
        ret = kind(k)().load_model(str(file))
        test = x[:64]
        np.testing.assert_array_equal(
            tree.predict(test, thread_count=1), ret.predict(test, thread_count=1)
        )
        meta["models"][k] = sha256(file.read_bytes()).hexdigest()
        log.append(
            dict(
                target=k,
                rows=len(x),
                features=x.shape[1],
                outputs=1 if z.ndim == 1 else z.shape[1],
                trees=tree.tree_count_,
                seconds=seconds,
                bytes=file.stat().st_size,
                file_sha=meta["models"][k],
            )
        )
    (folder / "models.json").write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n")
    return log


class Model:
    def __init__(self, folder=HOME):
        meta = json.loads((Path(folder) / "models.json").read_bytes())
        self.trees = {}
        require(set(meta["models"]) == set(MODELS), "Missing predictor")
        for key in MODELS:
            file = name(key, folder)
            require(
                sha256(file.read_bytes()).hexdigest() == meta["models"][key], "Changed predictor"
            )
            self.trees[key] = kind(key)().load_model(str(file))
        self.scale = np.asarray(meta["scale"], dtype=float)
        require(
            self.scale.shape == (16,) and np.isfinite(self.scale).all() and self.scale.min() > 0,
            "Invalid regressor scale",
        )

    def __call__(self, observation_only):
        y = observation(observation_only)
        n = len(y["question"])
        sites, req = predictors(y)

        def pred(k, x):
            return self.trees[k].predict_proba(x, thread_count=1)[:, 1]

        probs = [pred(k, sites).reshape(n, 8) for k in ("winner", "source")]
        same = pred("same", req)
        losses = np.zeros((n, 5, 4))
        losses[:, :-1] = (self.trees["loss"].predict(req, thread_count=1) * self.scale).reshape(
            n, 4, 4
        )
        return estimate(y, probs, same, losses)
