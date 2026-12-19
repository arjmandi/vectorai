"""Fit structure-aware whole-display forecasts using only the three named training strata."""

import time

import numpy as np
from catboost import CatBoostRegressor

from src.data import CACHE, OUT
from src.outlines import Outline, quality_features

from .common import write
from .potential_fit import rewards
from .scidata import load


def prepare():
    m = Outline(False)
    start = time.perf_counter()
    files = []
    for split in [1, 2, 3]:
        docs = load(f"reading_fit{split}")
        for lo in range(0, len(docs), 32):
            path = CACHE / f"outline_fit_{split}_{lo}.npz"
            files.append(path)
            if path.exists():
                continue
            data = {k + str(j): [] for j in range(3) for k in ["x", "y", "w"]}
            for r in docs[lo : lo + 32]:
                g, f, original = m.compile(r["sentences"], r["title"])
                for j, states in enumerate(g.vertices):
                    X = quality_features(f, states, j)
                    y = rewards(f["seq"], states, r["targets"][j])
                    data[f"x{j}"].append(X)
                    data[f"y{j}"].append(y - y.mean())
                    data[f"w{j}"].append(np.full(len(y), 1.0 / len(y), dtype="f"))
            np.savez(path, **{k: np.concatenate(v) for k, v in data.items()})
            if lo % 64 == 0:
                print(split, lo + 32, "elapsed", round(time.perf_counter() - start, 1), flush=True)
    return files


def train():
    t0 = time.perf_counter()
    files = prepare()
    log = []
    for j in [0, 1, 2]:
        start = time.perf_counter()
        x, y, w = [
            np.concatenate([np.load(path)[k + str(j)] for path in files]) for k in ["x", "y", "w"]
        ]
        model = CatBoostRegressor(
            iterations=560,
            depth=7,
            learning_rate=0.078,
            random_seed=2745 + j,
            thread_count=3,
            allow_writing_files=False,
            verbose=False,
        )
        model.fit(x, y, sample_weight=w / w.mean())
        dst = OUT / f"outline-{j}.cbm"
        model.save_model(str(dst))
        log.append(
            dict(
                level=j,
                views=len(y),
                features=x.shape[1],
                train_s=time.perf_counter() - start,
                elapsed_s=time.perf_counter() - t0,
                bytes=dst.stat().st_size,
            )
        )
        print(log[-1], flush=True)
        del x, y, w, model
        write("outline_training", log)


if __name__ == "__main__":
    train()
