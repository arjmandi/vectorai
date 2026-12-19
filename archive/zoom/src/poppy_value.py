"""Train only from numerical labels of other books. Predict both levels and contrasts."""

from dataclasses import dataclass

import numpy as np

from .guten import check
from .poppy_features import BLOCKS

LEVELS = ("absolute", "centered")
READOUT = ("f1", "hit")
ROUNDS = (96, 192)
LOCAL = ("local",)
VOTE = (*LOCAL, "vote")
BINS = (*VOTE, "bin")
STEP = (*BINS, "step")
SETS = dict(
    local=LOCAL,
    vote=VOTE,
    bins=BINS,
    slope=(*VOTE, "slope"),
    tilt=(*VOTE, "slope", "tilt"),
    step=STEP,
    walk=(*STEP, "walk"),
    combined=BLOCKS,
    shuffle=BLOCKS,
)
DIRECT = ("local", "vote", "bins", "step")
PROPOSED = ("slope", "tilt", "walk", "combined")
ORDER = tuple(SETS)
SEED = 871621
FOLDS = 4
MARGIN = 2.0


def center(y, widths):
    sizes = np.asarray(widths, dtype="i8").ravel()
    check(sizes.sum() == len(y) and (sizes > 0).all() and y.ndim == 2 and np.isfinite(y).all())
    start = np.cumsum(sizes) - sizes
    d = np.add.reduceat(y, start, axis=0) / sizes[:, None]
    return y - np.repeat(d, sizes, axis=0)


def scramble(sizes):
    rng = np.random.default_rng(SEED + 204)
    ids = np.arange(sum(map(int, np.ravel(sizes))), dtype="i")
    start = 0
    for n in np.ravel(sizes):
        rng.shuffle(ids[start : start + int(n)])
        start += int(n)
    return ids


def layout(fields):
    prefix = np.array([k.split("__", 1)[0] for k in fields])
    check(set(prefix) == set(BLOCKS))
    return {k: np.flatnonzero(np.isin(prefix, v)) for k, v in SETS.items()}


def alter(x, fields, sizes):
    check(x.shape == (int(np.sum(sizes)), len(fields)))
    order = scramble(sizes)
    fixed = layout(fields)["step"]
    moved = np.ones(len(fields), bool)
    moved[fixed] = False
    a = x.copy()
    a[:, moved] = x[order[:, None], np.flatnonzero(moved)]
    check(np.array_equal(a[:, fixed], x[:, fixed]))
    return a


def transform(x, fields, sizes, method, indices):
    check(tuple(indices) == ORDER and method in SETS)
    if method == "shuffle":
        return alter(x, fields, sizes)
    return np.ascontiguousarray(x[:, indices[method]])


def folds(n, skip):
    check(n % FOLDS == 0 and 0 <= skip < FOLDS)
    keep = np.arange(n) % FOLDS != skip
    return np.flatnonzero(keep), np.flatnonzero(~keep)


@dataclass(frozen=True)
class Book:
    code: str
    x: np.ndarray
    fields: tuple
    sizes: np.ndarray
    y: np.ndarray | None = None

    def audit(self):
        check(self.x.ndim == 2 and self.x.shape == (int(self.sizes.sum()), len(self.fields)))
        check(np.isfinite(self.x).all() and self.sizes.ndim == 2 and self.sizes.shape[1] == 3)
        check((self.sizes > 0).all())
        if self.y is not None:
            check(self.y.shape == (len(self.x), 2) and np.isfinite(self.y).all())
            check(
                np.all((self.y >= 0) & (self.y <= 1))
                and (self.y[:, 1] == np.rint(self.y[:, 1])).all()
            )
        return self


def training(books):
    check(all(t.y is not None for t in books))
    sizes = np.vstack([b.sizes for b in books]).astype("i8").ravel()
    x = np.vstack([b.y for b in books]).astype("d")
    y = np.column_stack([x, center(x, sizes)])
    w = np.repeat(1.0 / sizes, sizes)
    check(np.allclose(np.add.reduceat(w, np.cumsum(sizes) - sizes), 1))
    w /= w.mean()
    fields = books[0].fields
    check(all(t.fields == fields for t in books))
    check(len(set(t.code for t in books)) == len(books))
    return y, w


def fit(x, y, w):
    import lightgbm as lgb

    check(y.shape == w.shape == (len(x),))
    settings = dict(
        objective="regression_l2",
        metric="None",
        learning_rate=0.05,
        num_leaves=11,
        max_depth=4,
        min_data_in_leaf=32,
        lambda_l2=MARGIN,
        max_bin=63,
        num_threads=1,
        seed=SEED,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )
    model = lgb.train(settings, lgb.Dataset(x, label=y, weight=w), num_boost_round=max(ROUNDS))
    check(model.num_trees() == max(ROUNDS))
    return model


def evaluate(model, x):
    y = np.column_stack(
        [model.predict(x, raw_score=True, num_iteration=r, num_threads=1) for r in ROUNDS]
    )
    check(y.shape == (len(x), len(ROUNDS)) and np.isfinite(y).all())
    return y


def filename(k, target):
    return f"{k}_{LEVELS[target // 2]}_{READOUT[target % 2]}"
