"""Training-only alignment heads. Training features for the ranker are cross-fitted by document."""

import argparse
import time

import numpy as np
from catboost import CatBoostRegressor

from .accounts_data import HOME, LEVELS
from .common import write


def train(threads=3, folds=4):
    with np.load(HOME / "data-train.npz") as f:
        X, Y, ptr = f["X"], f["Y"], f["ptr"]
    n = len(ptr) - 1
    rng = np.random.default_rng(907)
    part = np.repeat(rng.permutation(n) % folds, np.diff(ptr))
    size = np.repeat(np.diff(ptr), np.diff(ptr))
    out = np.zeros_like(Y)
    rows = []
    for j, key in enumerate(LEVELS):
        y = Y[:, j].copy()
        y[:, 5] = np.log(y[:, 5])
        for k in [-1, *range(folds)]:
            use = (part != k) & np.isfinite(y[:, 0])
            tick = time.perf_counter()
            scales = y[use].std(0)
            tree = CatBoostRegressor(
                iterations=340,
                depth=6,
                learning_rate=0.07,
                loss_function="MultiRMSE",
                l2_leaf_reg=6,
                random_seed=3708,
                random_strength=0.5,
                thread_count=threads,
                allow_writing_files=False,
                verbose=False,
            )
            weight = np.minimum(2.0, np.sqrt(20.0 / size[use]))
            tree.fit(X[use], y[use] / scales, sample_weight=weight / weight.mean())
            if k == -1:
                tree.save_model(str(HOME / f"head-{key}.cbm"))
                np.save(HOME / f"scale-{key}.npy", scales)
            else:
                test = part == k
                out[test, j] = tree.predict(X[test], thread_count=threads) * scales
            rows.append(
                dict(head=key, fold=k, rows=int(use.sum()), seconds=time.perf_counter() - tick)
            )
            print(rows[-1], flush=True)
    np.savez_compressed(HOME / "pred-train.npz", yhat=out, ptr=ptr)
    write("accounts_fit", rows)


def predict(split, threads):
    table = []
    with np.load(HOME / f"data-{split}.npz") as f:
        X, ptr = f["X"], f["ptr"]
    est = []
    for key in LEVELS:
        model = CatBoostRegressor()
        model.load_model(str(HOME / f"head-{key}.cbm"))
        scale = np.load(HOME / f"scale-{key}.npy")
        tick = time.perf_counter()
        est.append(model.predict(X, thread_count=threads) * scale)
        table.append(dict(head=key, rows=len(X), seconds=time.perf_counter() - tick))
    np.savez_compressed(HOME / f"pred-{split}.npz", yhat=np.stack(est, 1), ptr=ptr)
    write(f"accounts_fit_{split}", table)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("jobs", nargs="+", choices=["train", "dev", "test"])
    a = p.parse_args()
    for task in a.jobs:
        if task == "train":
            train(a.threads)
        else:
            predict(task, a.threads)
