"""Positive and unconstrained estimates of the cost balance in sections 671–673."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from .data import CACHE
from .reserve import KEYS, Balance, labels, positive
from .snell import require
from .snell_data import bound
from .snell_model import SEED, Step, folds, pack

HOME = CACHE / "reserve"


@dataclass(frozen=True)
class Logged(Step):
    def __call__(self, x):
        z = self.base + self.raw(x)
        require(np.max(np.abs(z)) < 70, "Unsafe log extrapolation")
        return np.minimum(self.limit, positive(z))


def train(x, y, future, limit, rounds, log):
    import lightgbm as lgb

    require(
        x.dtype == np.float32 and len(x) == len(y) and 1 <= rounds <= 48,
        "Incorrect local training dimensions",
    )
    loss = Balance(y, future, log)
    base = loss.constant()

    def objective(raw, training):
        require(training.num_data() == len(y), "Missing training rows")
        return loss.gradient(base + raw)

    params = dict(
        objective=objective,
        boosting="gbdt",
        metric="None",
        learning_rate=0.06,
        max_depth=4,
        num_leaves=12,
        min_data_in_leaf=48,
        max_bin=63,
        lambda_l2=4,
        num_threads=1,
        force_col_wise=True,
        deterministic=True,
        seed=SEED,
        verbosity=-1,
        boost_from_average=False,
        max_delta_step=1.0 if log else 0.0,
    )
    model = lgb.train(params, lgb.Dataset(x, label=y), num_boost_round=rounds)
    packed = (Logged if log else Step)(x.shape[1], base, limit, pack(model))
    if log:
        last = packed.table[:, :, 0] == -1
        require(np.abs(packed.table[:, :, 1][last]).max() <= 0.06 + 1e-12, "Large log update")
    require(
        np.array_equal(packed.raw(x), model.predict(x, raw_score=True, num_threads=1)),
        "Packed and original model disagree",
    )
    return packed


def fits(x, target, name, level, article, rounds=48):
    n = len(article)
    require(target.shape == (n, 8) and len(x) == 8 and all(len(v) == n for v in x), "Bad history")

    def backward(rows, oof):
        z = np.full((len(rows), 8), np.nan)
        models = [None] * 8
        history = z if oof is None else oof
        for j in reversed(range(8)):
            model = train(
                x[j][rows],
                target[rows, j],
                history[:, j + 1 :],
                bound(level),
                rounds,
                not name.startswith("raw_"),
            )
            z[:, j] = model(x[j][rows])
            models[j] = model
        return models, z

    held = np.empty((n, 0))
    if name.startswith(("log_", "raw_")):
        assignments = folds(article)
        held = np.full((n, 8), np.nan)
        for f in range(4):
            training = np.flatnonzero(assignments != f)
            test = np.flatnonzero(assignments == f)
            require(not np.intersect1d(article[training], article[test]).size, "Article leakage")
            members, _ = backward(training, None)
            for k, model in enumerate(members):
                held[test, k] = model(x[k][test])
        require(np.isfinite(held).all(), "Missing continuation price")
    return backward(np.arange(n), held)


def file(name, level, home):
    require((name, level) in KEYS, "Unknown model")
    return Path(home) / f"{name}_{level}.npz"


def recover(name, level, digest, home=HOME):
    path = file(name, level, home)
    require(sha256(path.read_bytes()).hexdigest() == digest, "Changed reserve model")
    kind = Step if name.startswith("raw_") else Logged
    with np.load(path, allow_pickle=False) as store:
        require(set(store) == {"width", "base", *(f"t{i}" for i in range(8))}, "Malformed table")
        return [
            kind(int(store["width"][k]), float(store["base"][k]), bound(level), store[f"t{k}"])
            for k in range(8)
        ]


def fit(name, level, x, grades, article, home=HOME, rounds=48):
    path = file(name, level, home)
    path.parent.mkdir(exist_ok=True, parents=True)
    y = labels(grades, name, level)
    t = perf_counter()
    model, z = fits(x, y, name, level, article, rounds)
    elapsed = perf_counter() - t
    if not name.startswith("raw_"):
        require(np.min(z) > 0, "Lost the free action")
    np.savez_compressed(
        path,
        width=np.array([v.feature_count for v in model]),
        base=np.array([v.base for v in model]),
        **{f"t{i}": v.table for i, v in enumerate(model)},
    )
    digest = sha256(path.read_bytes()).hexdigest()
    layers = recover(name, level, digest, home)
    restored = np.column_stack([layer(data) for layer, data in zip(layers, x, strict=True)])
    require(np.array_equal(z, restored), "Lost a fitted forecast")
    option = name.startswith(("log_", "raw_"))
    return dict(
        name=name,
        level=level,
        rows=len(article),
        rounds=rounds,
        folds=4 if option else 0,
        trees=sum(len(k.table) for k in model),
        checks=(40 if option else 16) * len(article),
        bytes=path.stat().st_size,
        seconds=elapsed,
        sha256=digest,
        average=z.mean(),
        first=z[:, 0].mean(),
        minimum=z.min(),
        maximum=z.max(),
        zero=int((z == 0).sum()),
    )
