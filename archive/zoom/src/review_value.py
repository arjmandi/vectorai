"""Price the benefit of a review with few hard labels and many plausible explanations."""

import numpy as np
from scipy.special import expit, softmax

from .coalition import Distribution, relative
from .review_spend import DEPTH, prices


def law(logits, counts, temperature=1.0):
    """Single-component law with distinct addresses and explicit missing evidence."""
    if not 0.5 <= temperature <= 3:
        raise ValueError("Invalid temperature")
    w = np.exp(relative(logits) / temperature)
    return Distribution.from_components(w[:, None, :], counts, np.ones((len(w), 5, 1)))


def expected(distribution, mask):
    """Evaluate every supplied display, arbitrary shapes after the question axis."""
    y = np.asarray(mask)
    n, m = distribution.share.shape
    if y.ndim < 2 or y.shape[0] != n or y.shape[-1] != m or y.dtype != bool or not y.size:
        raise ValueError("Check display masks")
    # Compact nonzero positions. Do not recover coefficients by subtracting
    # almost equal powers of the total mass.
    block = y.reshape(-1, m)
    row, id_ = np.nonzero(block)
    owner = np.arange(len(block)) // (len(block) // n)
    counts = block.sum(1)
    h = int(counts.max())
    pos = np.arange(len(row)) - (counts.cumsum() - counts)[row]
    f = np.bincount(row, weights=distribution.share[owner[row], id_], minlength=len(block))
    score = np.zeros(len(block))
    for j in range(distribution.w.shape[1]):
        active = np.zeros((len(block), h))
        active[row, pos] = distribution.w[owner[row], j, id_]
        e = np.zeros((len(block), 5))
        e[:, 0] = 1.0
        for u in range(h):
            e[:, 1:] += active[:, u, None] * e[:, :-1]
        score += (e[:, 1:] * distribution.complete[owner, j]).sum(1)
    if max(f.max(), score.max()) > 1 + 1.0e-9 or (score > f + 1.0e-9).any():
        raise ArithmeticError("Incorrect probability")
    return score.reshape(y.shape[:-1]), f.reshape(y.shape[:-1])


def observations(base, words, names, tokens, lengths, prior=None):
    """One row per question. If prior is present, only its first eight can have changed."""
    a = np.asarray(base, "d")
    w = np.asarray(words)
    k = np.asarray(names)
    fee = prices(tokens)
    size = np.asarray(lengths)
    n = len(fee)
    if (
        a.shape != (n, 512)
        or w.shape != a.shape
        or k.shape != (n, 96)
        or w.min() < 1
        or k.dtype.kind not in "iu"
        or k.min() < 0
        or k.max() >= 512
        or np.any(np.diff(np.sort(k, axis=1), axis=1) == 0)
        or size.shape != (n,)
        or not np.isfinite(a).all()
    ):
        raise ValueError("Check purchase input")
    if prior is not None:
        z = np.asarray(prior, "d")
        if z.shape != (n, 8) or not np.isfinite(z).all():
            raise ValueError("Can reveal exactly eight updated logits")
        a = a.copy()
        delta = z - np.take_along_axis(a, k[:, :8], axis=1)
        np.put_along_axis(a, k[:, :8], z, axis=1)
    order = np.argsort(-a, axis=1, kind="stable")
    u = np.take_along_axis(a, order, axis=1)
    p = expit(u)
    top = np.take_along_axis(w, order, 1)
    choice = [0, 1, 2, 3, 5, 7, 11, 15, 23, 31, 47, 63, 95, 127]
    grades = expit(np.take_along_axis(a, k, axis=1))
    info = grades * (1 - grades)
    uncertain = info.cumsum(1)[:, DEPTH[1:] - 1]
    soft = softmax(a, axis=1)
    entropy = -(soft * np.log(np.maximum(soft, 1.0e-100))).sum(1)
    spots = np.searchsorted(np.arange(512), order[:, 0])
    fields = [
        np.column_stack(
            [
                size,
                size**0.5,
                p.sum(1),
                p[:, 0],
                entropy,
                spots,
                top[:, 0],
                p[:, 1:].sum(1),
                info.sum(1),
                soft.max(1),
                (soft**2).sum(1),
            ]
        ),
        u[:, choice],
        u[:, :1] - u[:, choice],
        top[:, choice],
        fee[:, 1:],
        uncertain,
        p.cumsum(1)[:, choice],
        (p * (1 - p)).cumsum(1)[:, choice],
        np.take_along_axis(w, k, axis=1).cumsum(1)[:, DEPTH[1:] - 1],
        (k < 32).cumsum(1)[:, DEPTH[1:] - 1],
    ]
    for cap in (256, 512, 1024, 1536):
        boundary = (top.cumsum(1) <= cap).sum(1).clip(1, 511)
        d = np.arange(n)
        total = p.sum(1)
        fits = p.cumsum(1)[d, boundary - 1]
        margin = u[d, boundary - 1] - u[d, boundary]
        fields.append(
            np.column_stack([boundary, fits, total - fits, fits / (total + 1.0e-9), margin])
        )
    if prior is not None:
        fields.extend(
            [
                z,
                delta,
                np.abs(delta),
                np.column_stack(
                    [delta.std(1), delta.mean(1), np.max(delta, axis=1), np.min(delta, axis=1)]
                ),
            ]
        )
    # Simple control trades decreasing uncertainty against the cost of each prefix.
    simple = np.column_stack([np.zeros(n), np.sqrt(uncertain.clip(min=0))])
    return np.hstack(fields).astype("f"), simple


class Regressor:
    def __init__(self, kind):
        if kind not in ("tree", "ridge", "mean"):
            raise ValueError("Unknown estimator")
        self.kind = kind

    def fit(self, x, y):
        if y.ndim != 2 or len(y) != len(x) or not np.isfinite(y).all():
            raise ValueError("Check outcomes")
        if self.kind == "mean":
            self.constant = y.mean(0)
        elif self.kind == "ridge":
            self.mean = x.mean(0, dtype="d")
            self.scale = x.std(0, dtype="d").clip(min=1.0e-6)
            a = self.design(x)
            h = np.eye(a.shape[1]) * len(a) * 0.35
            h[-1, -1] = 0.01
            self.theta = np.linalg.solve(a.T @ a + h, a.T @ y)
        else:
            from catboost import CatBoostRegressor

            self.tree = CatBoostRegressor(
                iterations=96,
                depth=4,
                learning_rate=0.065,
                border_count=32,
                random_seed=3188,
                loss_function="MultiRMSE",
                thread_count=2,
                verbose=False,
                l2_leaf_reg=6.0,
                allow_writing_files=False,
            )
            self.tree.fit(x, y)
        return self

    def design(self, x):
        return np.column_stack([((x - self.mean) / self.scale).clip(-6, 6), np.ones(len(x))])

    def predict(self, x):
        if self.kind == "tree":
            return self.tree.predict(x, thread_count=1)
        if self.kind == "mean":
            return np.tile(self.constant, (len(x), 1))
        return self.design(x) @ self.theta

    def dump(self, path):
        if self.kind == "tree":
            self.tree.save_model(str(path.with_suffix(".cbm")))
        elif self.kind == "ridge":
            np.savez(path.with_suffix(".npz"), mean=self.mean, scale=self.scale, theta=self.theta)
        else:
            np.savez(path.with_suffix(".npz"), constant=self.constant)

    @classmethod
    def load(cls, kind, path):
        self = cls(kind)
        if kind == "tree":
            from catboost import CatBoostRegressor

            self.tree = CatBoostRegressor().load_model(str(path.with_suffix(".cbm")))
        else:
            with np.load(path.with_suffix(".npz")) as f:
                self.__dict__.update(dict(f))
        return self
