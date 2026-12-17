"""Training gradients for many disconnected three-level manuscripts in one operation."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .hickory import Design, Law

DISTRIBUTIONS = ("uniform", "design", "tilted")
LOSSES = ("joint", "independent", "regression")
ROUNDS = (96, 192, 384)
SCALE = 32.0


def standard(x):
    a = x - x.mean(0)
    return a / np.maximum(np.sqrt((a * a).mean(0)), 1.0e-7)


def weights(row, name):
    links = (row.paths.left, row.paths.right)
    if name == "tilted":
        return Law.create(
            links, [0.8 * np.clip(standard(x.x[:, 0].astype(float)), -3, 3) for x in row.states]
        )
    law = Law.create(links)
    if name == "uniform":
        return law
    if name != "design":
        raise ValueError("Invalid training law")
    for _, current, _ in Design.on(law).trace(law, 16):
        state = current
    return state


def side(choice, prior):
    if choice.shape[1] != len(prior):
        raise ValueError("Invalid neighboring level")
    active = choice > 0
    count = active.sum(1)
    average = choice @ prior
    top = np.where(count > 0, np.where(active, prior, -np.inf).max(1), 0.0)
    sd = np.sqrt(np.maximum(0.0, choice @ (prior**2) - average**2))
    peak = choice.max(1)
    return np.column_stack((count, peak, average, sd, top, top - average))


def features(row):
    """Only uniform graph features enter the fitted score at query time."""
    flat = weights(row, "uniform")
    raw = [np.asarray(z.x, dtype=float) for z in row.states]
    prior = [t[:, 0] for t in raw]
    result = []
    for j, (x, p) in enumerate(zip(raw, flat.marginal, strict=True)):
        if x.shape != (len(p), 234) or not np.isfinite(x).all():
            raise ValueError("Invalid view descriptors")
        n = len(p)
        missing = np.zeros((n, 6))
        before = side(flat.reverse[j - 1].T, prior[j - 1]) if j else missing
        after = side(flat.forward[j], prior[j + 1]) if j < 2 else missing
        a = x[:, :96]
        info = np.tile([j, n, prior[j].mean(), prior[j].std(), prior[j].max()], (n, 1))
        result.append(
            np.column_stack(
                (x, info, a - a.mean(0), standard(a), p, x[:, 0] - prior[j].max(), before, after)
            ).astype("f")
        )
    return result


def stack(items):
    return np.concatenate(
        [np.concatenate(level, axis=0) for level in zip(*items, strict=True)], axis=0
    )


def segments(widths):
    return np.repeat(np.arange(len(widths), dtype=np.int32), widths)


@dataclass(frozen=True)
class Chain:
    left: sparse.csr_array
    right: sparse.csr_array
    ids: tuple
    p: tuple
    n: int

    @classmethod
    def from_laws(cls, laws):
        m = len(laws)
        if not m or any(len(law.pair) != 2 for law in laws):
            raise ValueError("Expected three-level laws")
        matrices = []
        for j in range(2):
            matrix = sparse.block_diag(
                [sparse.coo_array(law.pair[j]) for law in laws], format="csr"
            )
            matrix.eliminate_zeros()
            matrices.append(matrix)
        levels = list(zip(*(law.marginal for law in laws), strict=True))
        ids = tuple(segments([len(p) for p in level]) for level in levels)
        prob = tuple(np.concatenate(level) for level in levels)
        return cls(*matrices, ids, prob, m)

    @property
    def size(self):
        return tuple(len(v) for v in self.p)

    def cut(self, x):
        a, b, c = self.size
        value = np.asarray(x, float)
        if value.shape != (a + b + c,) or not np.isfinite(value).all():
            raise ValueError("One finite residual per view")
        return value[:a], value[a : a + b], value[a + b :]

    def gradient(self, errors, loss):
        arr = self.cut(errors)
        e = tuple(p * x for p, x in zip(self.p, arr, strict=True))
        if loss == "regression":
            return np.concatenate(e)
        if loss not in ("joint", "independent"):
            raise ValueError("Invalid loss")
        means = [np.bincount(g, v, minlength=self.n) for g, v in zip(self.ids, e, strict=True)]
        if loss == "independent":
            return np.concatenate(
                [w * (v - m[g]) for w, v, m, g in zip(self.p, arr, means, self.ids, strict=True)]
            )
        mean = sum(means)
        a, b, c = arr
        g, h, j = self.ids
        u, v, w = self.p
        safe = np.where(v > 0, v, 1.0)
        ab = self.left.T @ a
        bc = self.right @ c
        first = u * (a - mean[g]) + self.left @ (b + bc / safe)
        middle = v * (b - mean[h]) + ab + bc
        last = w * (c - mean[j]) + self.right.T @ (b + ab / safe)
        return np.concatenate([first, middle, last])

    def objective(self, loss):
        if loss not in LOSSES:
            raise ValueError("Invalid loss")
        curv = (3 * SCALE * np.concatenate(self.p)).astype("f")

        def compute(scores, data):
            error = scores - data.get_label()
            grad = self.gradient(error, loss) * SCALE
            return grad.astype("f"), curv.copy()

        return compute


def fit(x, y, chain, loss, steps=ROUNDS[-1], threads=2):
    import lightgbm as lgb

    if (
        x.ndim != 2
        or len(x) != sum(chain.size)
        or not np.isfinite(x).all()
        or y.shape != (len(x),)
        or not np.isfinite(y).all()
        or np.any((y < 0) | (y > 1))
    ):
        raise ValueError("Training views and references differ")
    model = lgb.train(
        dict(
            objective=chain.objective(loss),
            learning_rate=0.18,
            num_leaves=31,
            max_depth=8,
            lambda_l2=12.0,
            feature_fraction=0.84,
            min_data_in_leaf=96,
            max_bin=127,
            num_threads=threads,
            seed=572379,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
            boost_from_average=False,
            feature_pre_filter=False,
        ),
        lgb.Dataset(x, label=y),
        num_boost_round=steps,
    )
    if model.current_iteration() != steps:
        raise ArithmeticError("Unexpected boosting length")
    return model
