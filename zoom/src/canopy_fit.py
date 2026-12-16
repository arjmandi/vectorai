"""Learn the source-conditioned information used in the response competition field."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from catboost import CatBoostClassifier

from .beacon import locate, observation, strength
from .beacon_field import predictors
from .canopy import probability, require
from .data import CACHE
from .rank_forecast import opening

CATEGORIES = ("positive", "residual", "pooled")
TARGETS = ("full", "cheap", *(k + "_" + s for k in CATEGORIES for s in ("any", "pair")))
HOME = CACHE / "canopy" / "models"
OTHERS = np.array([[j for j in range(8) if j != i] for i in range(8)], int)


def before(y, z):
    """For each intended source, identify every candidate with a higher score."""
    scores = strength(y, z)
    order = np.argsort(np.argsort(-scores, axis=1, kind="stable"), axis=1)
    return order[:, None, :] < order[:, :, None]


def local(y):
    n = len(y["question"])
    rank = np.broadcast_to(np.arange(8), (n, 8))
    place = np.argsort(opening(y), axis=1)
    x = y["head"]
    p = y["prior"]
    score = p + 2 * x[:, :, 2]
    base = np.stack(
        [
            rank,
            place,
            rank >= 3,
            place >= 3,
            p,
            p - p[:, :1],
            score,
            score - score.max(1, keepdims=True),
            x[:, :, 2],
            x[:, :, 3],
            x[:, :, 4],
            x[:, :, 5],
            y["ends"] - y["starts"],
            x[:, :, 1] - x[:, :, 0],
            x[:, :, 0] / y["lengths"],
            y["lengths"],
            rank == locate(y)[:, None],
            np.broadcast_to(y["question"][:, None], p.shape),
        ],
        axis=2,
    )
    return base.astype("f")


def pairs(y, rows, candidate, enriched):
    """Compare a proposed source with each of its seven possible rivals."""
    rivals = OTHERS[candidate]
    ii = rows[:, None]
    leading = enriched[rows, candidate][:, None, :]
    challenger = enriched[ii, rivals]
    repeat = np.broadcast_to(leading, challenger.shape)
    common = [y[k][ii, rivals] == y[k][rows, candidate, None] for k in ("initial", "last")]
    z = np.concatenate((repeat, challenger, challenger - repeat, np.stack(common, axis=2)), axis=2)
    require(np.isfinite(z).all(), "Nonfinite pair")
    return np.ascontiguousarray(z.reshape(-1, z.shape[-1]), dtype="f")


def design(y, raw, grades, source):
    """Use the ground truth only to form supervised examples."""
    features, _ = predictors(y)
    i, j = np.nonzero(source)
    require(len(i) == len(np.unique(i)) and len(i) > 0, "Invalid true positions")
    selected = features[i * 8 + j]
    pair = pairs(y, i, j, local(y))
    risk = before(y, raw)[i, j]
    somewhere = risk.any(1).astype(float)
    versus = risk[np.arange(len(i))[:, None], OTHERS[j]].ravel().astype(float)
    full = grades[i, j, 1].astype(float)
    empty = grades[i, j, 0].astype(float)
    yield "full", selected, full, np.ones(len(i))
    yield "cheap", selected, empty, np.ones(len(i))
    for label, unit in zip(CATEGORIES, (full, 1 - full, np.ones_like(full)), strict=True):
        yield label + "_any", selected, somewhere, unit
        yield label + "_pair", pair, versus, np.repeat(unit, 7)


def path(k, folder):
    require(k in TARGETS, "Unknown model")
    return Path(folder) / (k + ".cbm")


def fit(y, raw, grades, source, folder=HOME, iterations=192):
    dest = Path(folder)
    dest.mkdir(parents=True, exist_ok=True)
    records = []
    codes = {}
    for ix, (key, x, label, weight) in enumerate(design(y, raw, grades, source)):
        probability(label)
        probability(weight)
        valid = weight > 0
        require(
            valid.any()
            and len(x) == len(label) == len(weight)
            and 0 < np.average(label, weights=weight) < 1,
            "Empty prediction task",
        )
        model = CatBoostClassifier(
            iterations=iterations,
            depth=5,
            learning_rate=0.08,
            l2_leaf_reg=4,
            loss_function="CrossEntropy",
            random_seed=171145 + ix,
            border_count=64,
            thread_count=1,
            allow_writing_files=False,
            verbose=False,
        )
        start = perf_counter()
        model.fit(x[valid], label[valid], sample_weight=weight[valid])
        seconds = perf_counter() - start
        file = path(key, folder)
        model.save_model(str(file))
        copy = CatBoostClassifier().load_model(str(file))
        np.testing.assert_array_equal(
            model.predict_proba(x[:80], thread_count=1), copy.predict_proba(x[:80], thread_count=1)
        )
        codes[key] = sha256(file.read_bytes()).hexdigest()
        records.append(
            dict(
                name=key,
                n=len(label),
                used=int(valid.sum()),
                mass=float(weight.sum()),
                mean=float(np.average(label, weights=weight)),
                columns=x.shape[1],
                seconds=seconds,
                bytes=file.stat().st_size,
                sha256=codes[key],
            )
        )
    (dest / "models.json").write_text(json.dumps(codes, sort_keys=True, indent=2) + "\n")
    return records


@dataclass(frozen=True)
class Forecast:
    source: np.ndarray
    paid: np.ndarray
    cheap: np.ndarray
    any: np.ndarray
    rival: np.ndarray

    def checked(self):
        n = len(self.source)
        require(
            n > 0
            and self.source.shape == self.paid.shape == self.cheap.shape == (n, 8)
            and self.any.shape == (n, 3, 8)
            and self.rival.shape == (n, 3, 8, 8),
            "Wrong forecast shape",
        )
        for a in self.arrays():
            probability(a)
        require(
            np.all(self.source.sum(axis=1) <= 1 + 1e-12)
            and np.all(np.diagonal(self.rival, axis1=-2, axis2=-1) == 0),
            "Incoherent source",
        )
        return self

    def arrays(self):
        return self.source, self.paid, self.cheap, self.any, self.rival

    def cut(self, key):
        return Forecast(*(a[key] for a in self.arrays()))


def combine(values):
    return Forecast(
        *(np.concatenate(v) for v in zip(*(f.arrays() for f in values), strict=True))
    ).checked()


class Reader:
    def __init__(self, source, folder=HOME):
        codes = json.loads((Path(folder) / "models.json").read_bytes())
        require(set(codes) == set(TARGETS), "Missing estimator")
        self.models = {"source": source}
        for key, digest in codes.items():
            f = path(key, folder)
            require(sha256(f.read_bytes()).hexdigest() == digest, "Wrong estimator file")
            self.models[key] = CatBoostClassifier().load_model(str(f))

    def pass_once(self, y):
        n = len(y["question"])
        sites, _ = predictors(y)
        i, j = np.indices((n, 8)).reshape(2, -1)
        pair = pairs(y, i, j, local(y))

        def evaluate(key, wide=False):
            x = pair if wide else sites
            values = self.models[key].predict_proba(x, thread_count=1)[:, 1]
            return values.reshape(n, 8, 7) if wide else values.reshape(n, 8)

        prior = evaluate("source")
        prior = prior / np.maximum(1, prior.sum(axis=1, keepdims=True))
        rates = np.stack([evaluate(k + "_any") for k in CATEGORIES], axis=1)
        rivals = np.zeros((n, len(CATEGORIES), 8, 8))
        for a, label in enumerate(CATEGORIES):
            rivals[:, a, np.arange(8)[:, None], OTHERS] = evaluate(label + "_pair", True)
        return Forecast(prior, evaluate("full"), evaluate("cheap"), rates, rivals).checked()

    def __call__(self, data, batch=512):
        y = observation(data)
        require(type(batch) is int and batch >= 1, "Invalid prediction batch")
        return combine(
            [
                self.pass_once({k: v[j : j + batch] for k, v in y.items()})
                for j in range(0, len(y["question"]), batch)
            ]
        )
