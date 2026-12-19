"""Conditional chance that THIS paid record is the winner. No other paid reply enters."""

import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from catboost import CatBoostClassifier

from .beacon import observation, require, strength
from .beacon_field import predictors
from .data import CACHE
from .lantern import CELL
from .opportunity import signal

HOME = CACHE / "chime"
NAMES = ("winner", "source")
LEVELS = ("direct", "2", "5", "15")


def time_from(q, p):
    require(
        p.shape == q.shape and np.all((0 < p) & (p < 1)) and np.all((q >= 0) & (q <= 1 + 1e-12)),
        "Probability outside its domain",
    )
    return -np.log(np.clip(q, 1e-12, 1 - 1e-12)) / (1 - p)


def paid_features(y, sites, i, j, paid):
    record = np.asarray(paid, float)
    require(
        record.shape == (len(i), 7)
        and i.shape == j.shape
        and np.isfinite(record).all()
        and (record[:, 0] < record[:, 1]).all()
        and (record[:, 6] > 0).all(),
        "Not a paid answer",
    )
    a, b = y["starts"][i, j], y["ends"][i, j]
    s, t = record[:, 0], record[:, 1]
    strength = record[:, 2] - 0.5 * record[:, 3]
    similarity = np.maximum(0, np.minimum(b, t) - np.maximum(a, s)) / (
        np.maximum(b, t) - np.minimum(a, s)
    )
    extra = np.column_stack(
        (
            strength,
            y["prior"][i, j] + 1.5 * strength,
            s == a,
            b == t,
            t - s,
            s - a,
            t - b,
            similarity,
            (t - s) / (b - a),
            record[:, 2] - y["head"][i, j, 2],
        )
    )
    return np.ascontiguousarray(
        np.column_stack((sites[i * 8 + j], record, extra)), dtype=np.float32
    )


def positions(y):
    return np.repeat(np.arange(len(y["question"])), 8), np.tile(np.arange(8), len(y["question"]))


def truth(y, raw, source):
    winner = np.argmax(strength(y, raw), axis=1)
    require(winner.shape == (len(source),) and source.shape == raw.shape[:2], "Invalid targets")
    return {"winner": np.arange(8) == winner[:, None], "source": source.astype(bool)}


def fit(y, raw, source, folder=HOME, rounds=192):
    y = observation(y)
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    require(1 <= rounds <= 192, "Invalid tree count")
    inputs = paid_features(y, predictors(y)[0], *positions(y), raw.reshape(-1, 7))
    records = []
    hashes = {}
    for j, (name, klass) in enumerate(truth(y, raw, source).items()):
        z = klass.ravel().astype(int)
        require(0 < z.sum() < len(z), "Missing positive or negative class")
        learner = CatBoostClassifier(
            iterations=rounds,
            learning_rate=0.08,
            depth=5,
            border_count=64,
            l2_leaf_reg=4,
            random_seed=428319 + j,
            loss_function="Logloss",
            thread_count=1,
            verbose=False,
            allow_writing_files=False,
        )
        t = perf_counter()
        learner.fit(inputs, z)
        elapsed = perf_counter() - t
        dest = folder / (name + ".cbm")
        learner.save_model(str(dest))
        recovered = CatBoostClassifier().load_model(str(dest))
        np.testing.assert_array_equal(
            learner.predict_proba(inputs[:200], thread_count=1),
            recovered.predict_proba(inputs[:200], thread_count=1),
        )
        hashes[name] = sha256(dest.read_bytes()).hexdigest()
        records.append(
            dict(
                target=name,
                n=len(inputs),
                positives=z.sum(),
                features=inputs.shape[1],
                trees=learner.tree_count_,
                bytes=dest.stat().st_size,
                seconds=elapsed,
                sha=hashes[name],
            )
        )
    (folder / "inventory.json").write_text(json.dumps(hashes, sort_keys=True, indent=2) + "\n")
    return records


class Chance:
    def __init__(self, folder=HOME):
        root = Path(folder)
        files = json.loads((root / "inventory.json").read_text())
        self.models = {}
        require(set(files) == set(NAMES), "Missing clock probability")
        for key in NAMES:
            path = root / (key + ".cbm")
            require(sha256(path.read_bytes()).hexdigest() == files[key], "Changed clock model")
            self.models[key] = CatBoostClassifier().load_model(str(path))

    def predict(self, name, x):
        return self.models[name].predict_proba(x, thread_count=1)[:, 1]


class Observation:
    def __init__(self, y, tables, classifier):
        self.y = observation(y)
        self.sites = predictors(self.y)[0]
        self.tables = tables
        self.direct = classifier

    def chance(self, key, level, i, j, raw):
        require(key in NAMES and level in LEVELS, "Unknown winner event")
        if level == "direct":
            return self.direct.predict(key, paid_features(self.y, self.sites, i, j, raw))
        h = int(level)
        obs = np.column_stack((self.y["starts"][i, j], self.y["ends"][i, j]))
        mark = CELL[h][signal(obs, raw)]
        law = self.tables[key, h]
        p = law.prior[i, j]
        yes = law.yes[i, j, mark] * p
        return yes / (yes + (1 - p) * law.no[i, j, mark])

    def clock(self, key, level, i, j, raw):
        prob = self.chance(key, level, i, j, raw)
        return time_from(prob, self.tables[key, 2].prior[i, j])

    def replay(self, key, level, raw):
        """For offline replay only. Every row of features has one local paid observation."""
        ix = positions(self.y)
        return self.clock(key, level, *ix, raw.reshape(-1, 7)).reshape(-1, 8)


def calibration(target, name, level, prior, times):
    require(
        target.shape == prior.shape == times.shape
        and np.all(np.isfinite(times))
        and np.all(times >= 0)
        and np.all(prior > 0)
        and np.all(prior < 1),
        "Bad calibration record",
    )
    q = np.exp(-(1 - prior) * times)
    rank = np.exp(-prior * times)
    values = np.sort(rank.ravel())
    i = np.arange(len(values))
    ks = max(np.max((i + 1) / len(values) - values), np.max(values - i / len(values)))
    n = len(q)
    j = np.arange(n)
    champion = times.argmin(1)
    first = prior.argmax(1)

    def loss(p):
        return np.mean(np.square(target - p))

    cov = np.corrcoef(rank.T)
    require(np.isfinite(cov).all(), "Degenerate calibration")
    return dict(
        target=name,
        law=level,
        n=n,
        prior_brier=loss(prior),
        paid_brier=loss(q),
        prior_correct=int(target[j, first].sum()),
        time_correct=int(target[j, champion].sum()),
        hits=int(target.sum()),
        total=q.sum(1).mean(),
        uniform_ks=ks,
        uniform_mean=rank.mean(),
        largest_corr=np.max(abs(cov - np.eye(8))),
        prior_top=np.square(target[j, first] - prior[j, first]).mean(),
        paid_top=np.square(target[j, first] - q[j, first]).mean(),
    )
