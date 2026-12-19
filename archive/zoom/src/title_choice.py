"""Select which already compiled excerpt records justify a generated title."""

from dataclasses import dataclass

import numpy as np


def describe(words, credits, small, large):
    """Fixed pre-generation evidence only. No target availability, generation or clock."""
    n = len(words)
    z = np.asarray(credits, dtype=float)
    a, b = [np.asarray(ids, dtype=int) for ids in (small, large)]
    if not n or z.shape != (n, 2, 4) or np.any(z < 0) or not np.isfinite(z).all():
        raise ValueError("Check credits")
    if len(np.setdiff1d(a, b)):
        raise ValueError("Views do not describe an expanding record")
    x = [np.log1p(n), len(a), len(b)]
    for ids in (a, b, np.arange(n)):
        if len(ids) and (ids[0] < 0 or ids[-1] >= n or (np.diff(ids) <= 0).any()):
            raise ValueError("Invalid source order")
        t = ids / max(n, 1)
        subset = [words[i] for i in ids]

        def proportion(key, s=subset):
            return sum(key(v) for v in s) / max(1, len(s))

        x.extend(
            [
                0 if not len(ids) else 1 + (np.diff(ids) > 1).sum(),
                float(t.min(initial=1.0)),
                float(t.max(initial=0.0)),
                float(t.sum() / max(1, len(ids))),
                len(set(subset)) / max(1, len(ids)),
                proportion(lambda v: len(v)),
                proportion(lambda v: any(c.isnumeric() for c in v)),
                proportion(lambda v: v.isupper()),
                proportion(lambda v: v.istitle()),
                proportion(lambda v: v.endswith((".", ":", ";", "?", "!"))),
            ]
        )
    for k in (0, 1):
        for j in (0, 1, 2, 3):
            y = z[:, k, j]
            h = y.sum()
            p = (y + 1e-12) / (h + n * 1e-12)
            x.extend([h, y.mean(), y.max(), y.std(), -(p * np.log(p)).sum() / np.log(n + 1)])
            for ids in (a, b):
                u = y[ids]
                x.extend(
                    [
                        p[ids].sum(),
                        u.sum() / max(1, len(ids)),
                        u.min(initial=1.0),
                        u.max(initial=0.0),
                    ]
                )
    x.extend(
        [
            np.sum(np.minimum(z[:, 0, j], z[:, 1, j]))
            / (np.sum(np.maximum(z[:, 0, j], z[:, 1, j])) + 1e-8)
            for j in range(4)
        ]
    )
    x.append(-float(z[a, 0, 1].sum() / (12 + len(a))))
    return np.array(x, float)


def buy(value, amount):
    score = np.asarray(value, dtype=float)
    if (
        score.ndim != 1
        or not np.isfinite(score).all()
        or not isinstance(amount, (int, np.integer))
        or not 0 <= amount <= len(score)
    ):
        raise ValueError("Invalid title allocation")
    out = np.zeros(len(score), bool)
    out[np.argsort(-score, kind="stable")[:amount]] = True
    return out


@dataclass
class Predictor:
    mean: list
    scale: list
    weight: list
    offset: float
    penalty: float

    @classmethod
    def train(cls, x, y, penalty):
        x, y = np.asarray(x, float), np.asarray(y, float)
        if (
            x.ndim != 2
            or len(x) < 2
            or y.shape != (len(x),)
            or penalty <= 0
            or not np.isfinite(penalty)
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
        ):
            raise ValueError("Insufficient or invalid fitting data")
        center = x.mean(0)
        scale = np.maximum(1e-5, x.std(0))
        data = np.clip((x - center) / scale, -4.0, 4.0)
        mean = y.mean()
        w = np.linalg.solve(
            data.T @ data + np.eye(x.shape[1]) * len(x) * penalty, data.T @ (y - mean)
        )
        return cls(center.tolist(), scale.tolist(), w.tolist(), float(mean), float(penalty))

    def predict(self, x):
        data = np.asarray(x, dtype=float)
        if (
            data.ndim not in (1, 2)
            or data.shape[-1] != len(self.mean)
            or not np.isfinite(data).all()
        ):
            raise ValueError("Check input values")
        return np.clip((data - self.mean) / self.scale, -4.0, 4.0) @ self.weight + self.offset


def fit(x, y, folds, quota=0.5, penalties=(0.01, 0.1, 1.0, 10.0, 100.0)):
    """Select ridge regularization on out-of-fold *decisions*. Unlabeled items consume quota."""
    x, y, f = np.asarray(x), np.asarray(y), np.asarray(folds)
    if len(x) != len(y) or len(y) != len(f) or len(np.unique(f)) < 2 or not 0 < quota < 1:
        raise ValueError("Check fold assignment or quota")
    ok = np.isfinite(y)
    table = []
    for penalty in penalties:
        z = np.full(len(y), np.nan)
        for k in np.unique(f):
            use = (f != k) & ok
            model = Predictor.train(x[use], y[use], penalty)
            z[f == k] = model.predict(x[f == k])
        sel = buy(z, round(quota * len(x)))
        table.append(
            dict(
                penalty=penalty,
                change=float((sel[ok] * y[ok]).mean()),
                selected=int(sel.sum()),
                labeled=int(sel[ok].sum()),
                mse=float(np.mean((z[ok] - y[ok]) ** 2)),
            )
        )
    best = max(table, key=lambda q: q["change"])
    return Predictor.train(x[ok], y[ok], best["penalty"]), table
