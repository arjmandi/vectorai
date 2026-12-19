"""Matched direct estimates of realized action differences without a likelihood integral."""

import json
import time

import numpy as np
from catboost import CatBoostRegressor

from src.opportunity import design
from src.opportunity_net import distribution

from .common import write
from .value_read import FOLDER, PICK, Calls, crop, menu, models


def xvector(a, m):
    x, _, w = design(a, a["prior"].shape[1])
    order = m.opening
    i = np.arange(len(x))[:, None]
    # Provide rich candidate cues, requested prices and all opened statistics.
    return np.column_stack(
        (x[i, order].reshape(len(x), -1), w[i, order].reshape(len(x), -1), m.cost)
    ).astype("f")


def save(k):
    return FOLDER / f"comparison-{k}.npz"


def file(k):
    return FOLDER / f"compare-{k}.cbm"


def fit():
    data = Calls("tune")
    net = models(json.loads(PICK.read_bytes())["chosen"])
    rows = []
    for k in (2, 4, 8):
        t = time.perf_counter()
        a = crop(data.a, k)
        d = distribution(net, a, k)
        m = menu(a)
        y = data.payoffs(m, d, 0.25)[:, :, [1, 2]]
        target = (y - y[:, :1]).reshape(len(y), -1)
        x = xvector(a, m)
        avg = x.mean(0)
        std = np.maximum(x.std(0), 0.05)
        design_ = np.column_stack((np.ones(len(x)), (x - avg) / std)).astype("d")
        scale = np.eye(design_.shape[1]) * len(x) * 0.04
        scale[0, 0] = 0
        coef = np.linalg.solve(design_.T @ design_ + scale, design_.T @ target)
        # Compress redundant changes. Constant differences remain in the intercept.
        center = target.mean(0)
        _, singular, vt = np.linalg.svd(target - center, full_matrices=False)
        r = min(28, len(vt))
        basis = vt[:r].copy()
        components = (target - center) @ basis.T
        tree = CatBoostRegressor(
            loss_function="MultiRMSE",
            iterations=180,
            depth=5,
            learning_rate=0.066,
            l2_leaf_reg=6.0,
            random_seed=14262,
            thread_count=2,
            verbose=False,
            allow_writing_files=False,
        )
        tree.fit(x, components)
        tree.save_model(str(file(k)))
        np.savez(
            save(k),
            slope=coef[1:] / std[:, None],
            intercept=coef[0] - (avg / std) @ coef[1:],
            center=center,
            basis=basis,
        )
        elapsed = time.perf_counter() - t
        share = np.sum(singular[:r] ** 2) / np.sum(singular**2)
        rows.append(
            dict(
                k=k,
                n=len(x),
                features=x.shape[1],
                outputs=target.shape[1],
                rank=r,
                variance=share,
                seconds=elapsed,
                bytes=save(k).stat().st_size + file(k).stat().st_size,
            )
        )
        print(k, round(share, 4), round(elapsed, 3), flush=True)
    write("value_comparison_fit", rows)


class Regression:
    def __init__(self, k, kind):
        if kind not in ("ridge", "tree"):
            raise ValueError(kind)
        with np.load(save(k)) as t:
            self.data = dict(t)
        self.tree = CatBoostRegressor().load_model(str(file(k))) if kind == "tree" else None

    def predict(self, a, m):
        x = xvector(a, m)
        if self.tree:
            c = self.tree.predict(x, thread_count=1)
            y = c @ self.data["basis"] + self.data["center"]
        else:
            y = x @ self.data["slope"] + self.data["intercept"]
        values = y.reshape(len(y), -1, 2)
        return values - values[:, :1]


if __name__ == "__main__":
    fit()
