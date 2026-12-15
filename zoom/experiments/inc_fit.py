import time

import numpy as np
from catboost import CatBoostRegressor

from src.data import CACHE, OUT
from src.increments import examples
from src.overview import document_features, tokens

from .scidata import load


def fit():
    p = CACHE / "inc_train.npz"
    if not p.exists():
        start = time.perf_counter()
        rng = np.random.default_rng(42)
        xy = {k: [] for k in ("x0", "x1", "x2", "y0", "y1", "y2")}
        for i, row in enumerate(load("learn")):
            f = document_features(row["sentences"], row["title"])
            refs = [tokens(v) for v in row["targets"]]
            for j, x, y in examples(f, refs, rng):
                xy["x" + str(j)].append(x)
                xy["y" + str(j)].append(y)
            if i % 50 == 0:
                print(i, time.perf_counter() - start, flush=True)
        for k in xy:
            xy[k] = np.concatenate(xy[k]).astype("f")
        np.savez(p, **xy)
        del xy
    d = np.load(p)
    for j in range(3):
        model = CatBoostRegressor(
            iterations=210,
            depth=7,
            learning_rate=0.13,
            loss_function="RMSE",
            thread_count=3,
            random_seed=338,
            allow_writing_files=False,
            verbose=False,
        )
        model.fit(d["x" + str(j)], d["y" + str(j)])
        model.save_model(str(OUT / f"increment-{j}.cbm"))
        print("level", j, "done", flush=True)


if __name__ == "__main__":
    fit()
