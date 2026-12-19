"""Learn two conditional distributions for each candidate using cheap features alone."""

import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from catboost import CatBoostClassifier

from .beacon import observation, require, strength
from .beacon_field import predictors
from .data import CACHE
from .lantern import categories, check_p

HOME = CACHE / "lantern" / "models"
TASKS = ("winner", "source")


def training(y, raw, source):
    o = observation(y)
    winner = strength(o, raw).argmax(1)
    events = (winner[:, None] == np.arange(8), source)
    inputs = predictors(o)[0]
    z = categories(o, raw).ravel()
    for name, e in zip(TASKS, events, strict=True):
        t = e.astype(np.float32).reshape(-1)
        require(
            len(t) == len(z) and np.isin(t, [0, 1]).all() and 0 < t.sum() <= len(winner),
            "Wrong event record",
        )
        counts = np.ones((2, 15))
        np.add.at(counts, (t.astype(int), z), 1)
        yield name, np.column_stack((inputs, t)), z, counts


def fit(y, raw, source, folder=HOME, rounds=192):
    path = Path(folder)
    path.mkdir(parents=True, exist_ok=True)
    metadata = {}
    report = []
    for ix, (key, x, z, counts) in enumerate(training(y, raw, source)):
        model = CatBoostClassifier(
            iterations=rounds,
            depth=5,
            learning_rate=0.08,
            l2_leaf_reg=4,
            border_count=64,
            random_seed=612435 + ix,
            thread_count=1,
            loss_function="MultiClass",
            allow_writing_files=False,
            verbose=False,
        )
        start = perf_counter()
        model.fit(x, z)
        seconds = perf_counter() - start
        dest = path / (key + ".cbm")
        model.save_model(str(dest))
        check = CatBoostClassifier().load_model(str(dest))
        np.testing.assert_array_equal(
            check.predict_proba(x[:64], thread_count=1), model.predict_proba(x[:64], thread_count=1)
        )
        digest = sha256(dest.read_bytes()).hexdigest()
        metadata[key] = dict(sha256=digest, add_one=counts.tolist())
        report.append(
            dict(
                target=key,
                rows=len(x),
                winners=int(x[:, -1].sum()),
                columns=x.shape[1],
                states=len(model.classes_),
                seconds=seconds,
                bytes=dest.stat().st_size,
                sha256=digest,
            )
        )
    (path / "manifest.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return report


class Response:
    def __init__(self, folder=HOME):
        root = Path(folder)
        metadata = json.loads((root / "manifest.json").read_text())
        require(set(metadata) == set(TASKS), "Missing tasks")
        self.unconditional = {}
        self.models = {}
        for key, x in metadata.items():
            dest = root / (key + ".cbm")
            require(x["sha256"] == sha256(dest.read_bytes()).hexdigest(), "Wrong channel file")
            self.models[key] = CatBoostClassifier().load_model(str(dest))
            counts = np.asarray(x["add_one"], float)
            require(counts.shape == (2, 15) and counts.min() >= 1, "Incorrect frequencies")
            self.unconditional[key] = check_p(counts / counts.sum(1, keepdims=True))

    def predict(self, y, task, constant=False, batch=256):
        require(task in TASKS and type(batch) is int and batch >= 1, "Unknown forecast")
        y = observation(y)
        n = len(y["question"])
        if constant:
            return np.broadcast_to(self.unconditional[task], (n, 8, 2, 15))
        model = self.models[task]
        labels = np.asarray(model.classes_, int)
        require(
            len(set(labels)) == len(labels) and min(labels) >= 0 and max(labels) < 15, "Bad states"
        )
        # A tiny floor covers an absent category on a small training fold.
        result = np.full((n, 8, 2, 15), 1e-14)
        for start in range(0, n, batch):
            s = slice(start, start + batch)
            x = predictors({k: v[s] for k, v in y.items()})[0]
            x = np.column_stack((np.repeat(x, 2, axis=0), np.tile(np.arange(2, dtype="f"), len(x))))
            p = model.predict_proba(x, thread_count=1)
            result[s][..., labels] = p.reshape(-1, 8, 2, len(labels))
        return check_p(result / result.sum(3, keepdims=True), 15)
