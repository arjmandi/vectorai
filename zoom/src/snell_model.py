"""Backward local price learning. The small packed tree evaluator needs no training library."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from .data import CACHE
from .native import extension
from .snell import Loss, require
from .snell_data import KEYS, bound

HOME = CACHE / "snell"
SEED = 784305


def pack(model):
    trees = model.dump_model()["tree_info"]
    table = np.zeros((len(trees), 31, 2))
    table[:, :, 0] = -1

    def add(tree, t, j):
        require(j < 31, "Deeper than four splits")
        if "leaf_value" in tree:
            table[t, j] = (-1, tree["leaf_value"])
        else:
            require(
                tree["decision_type"] == "<=" and tree["missing_type"] != "Zero",
                "Unsupported split",
            )
            table[t, j] = (tree["split_feature"], tree["threshold"])
            add(tree["left_child"], t, 2 * j + 1)
            add(tree["right_child"], t, 2 * j + 2)

    for i, tree in enumerate(trees):
        add(tree["tree_structure"], i, 0)
    return table


@dataclass(frozen=True)
class Step:
    feature_count: int
    base: float
    limit: float
    table: np.ndarray

    def raw(self, x):
        require(
            x.ndim == 2 and x.shape[1] == self.feature_count and np.isfinite(x).all(),
            "Unknown feature width",
        )
        y = extension("snell").predict(x, self.table)
        require(np.isfinite(y).all(), "Nonfinite threshold model")
        return y

    def __call__(self, x):
        return np.clip(self.base + self.raw(x), 0, self.limit)


def fit_one(x, y, future, limit, rounds=48):
    import lightgbm as lgb

    require(
        0 < rounds <= 48
        and limit >= 1
        and np.isfinite(x).all()
        and len(x) == len(y)
        and x.dtype == np.float32,
        "Wrong fit",
    )
    score = Loss(y, future)
    base = score.constant()

    def objective(pred, data):
        require(data.num_data() == len(y), "Unexpected tree training rows")
        return score.gradient(pred + base)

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
    )
    data = lgb.Dataset(x, label=y)
    fitted = lgb.train(params, data, num_boost_round=rounds)
    model = Step(x.shape[1], base, limit, pack(fitted))
    expected = fitted.predict(x, raw_score=True, num_threads=1)
    actual = model.raw(x)
    require(np.array_equal(actual, expected), "Packed model changed a forecast")
    return model


def folds(article):
    keys, inverse = np.unique(article, return_inverse=True)
    require(len(keys) >= 4 and inverse.ndim == 1, "Too few article groups")
    out = (np.random.default_rng(SEED).permutation(len(keys)) % 4)[inverse]
    require(set(out) == set(range(4)), "Lost training fold")
    return out


def path_fit(x, targets, level, rows, continuation, rounds):
    """Use one full training subset or independent predictions supplied for its rows."""
    n = len(rows)
    require(
        len(x) == 8
        and n
        and targets.shape == (len(x[0]), 8)
        and all(len(t) == len(targets) for t in x),
        "Malformed fit inputs",
    )
    values = np.full((n, 8), np.nan)
    record = [None] * 8
    for j in reversed(range(8)):
        if continuation is None:
            conditional = values[:, j + 1 :]
        else:
            conditional = continuation[:, j + 1 :]
        subset = x[j][rows]
        record[j] = fit_one(subset, targets[rows, j], conditional, bound(level), rounds)
        values[:, j] = record[j](subset)
    return record, values


def crossfit(x, targets, level, article, rounds):
    group = folds(article)
    out = np.full_like(targets, np.nan, dtype=float)
    for f in range(4):
        rows = np.flatnonzero(group != f)
        hold = np.flatnonzero(group == f)
        require(len(np.intersect1d(article[rows], article[hold])) == 0, "Training article reused")
        layers, _ = path_fit(x, targets, level, rows, None, rounds)
        for j, model in enumerate(layers):
            out[hold, j] = model(x[j][hold])
    require(np.isfinite(out).all(), "Missing continuation forecasts")
    return out


def filename(name, level, folder):
    require((name, level) in KEYS, "Unknown model")
    return Path(folder) / f"{name}_{level}.npz"


def recover(name, level, digest, folder=HOME):
    path = filename(name, level, folder)
    require(sha256(path.read_bytes()).hexdigest() == digest, "Changed price model")
    with np.load(path, allow_pickle=False) as archive:
        require(
            set(archive) == {"base", "width", *(f"t{i}" for i in range(8))}, "Unknown model fields"
        )
        out = [
            Step(
                int(archive["width"][i]), float(archive["base"][i]), bound(level), archive[f"t{i}"]
            )
            for i in range(8)
        ]
    return out


def fit(name, level, x, grades, article, folder=HOME, rounds=48):
    path = filename(name, level, folder)
    path.parent.mkdir(exist_ok=True, parents=True)
    targets = grades.labels(name, level)
    n = len(article)
    start = perf_counter()
    if name.startswith("option_"):
        continuation = crossfit(x, targets, level, article, rounds)
    elif name == "inside":
        continuation = None
    else:
        continuation = np.empty((n, 0))
    trained, values = path_fit(x, targets, level, np.arange(n), continuation, rounds)
    elapsed = perf_counter() - start
    meta = dict(
        base=np.array([v.base for v in trained]),
        width=np.array([v.feature_count for v in trained]),
        **{f"t{i}": z.table for i, z in enumerate(trained)},
    )
    np.savez_compressed(path, **meta)
    digest = sha256(path.read_bytes()).hexdigest()
    layers = recover(name, level, digest, folder)
    restored = np.column_stack([layer(data) for layer, data in zip(layers, x, strict=True)])
    require(np.array_equal(values, restored), "Reload parity failed")
    return dict(
        name=name,
        level=level,
        rows=n,
        rounds=rounds,
        limit=bound(level),
        folds=4 if name.startswith("option_") else 0,
        features0=x[0].shape[1],
        features_paid=x[1].shape[1],
        trees=sum(len(k.table) for k in trained),
        checks=(40 if name.startswith("option_") else 16) * n,
        bytes=path.stat().st_size,
        seconds=elapsed,
        sha256=digest,
        average=values.mean(),
        first=values[:, 0].mean(),
        zero=int((values == 0).sum()),
    )
