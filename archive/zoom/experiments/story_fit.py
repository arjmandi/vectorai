"""Learn per-word narrative relevance forecasts. Never read a validation label in this module."""

import argparse
import time

import numpy as np
from catboost import CatBoostRegressor

from src.data import OUT

from .common import write
from .story_data import HOME, ids
from .story_features import stored

MODES = ("local", "flow")
TARGETS = ("book", "chapter")


def matrix(raw, mode):
    x = raw["local"]
    if mode == "flow":
        x = np.column_stack([x, raw["extra"]])
    elif mode != "local":
        raise ValueError(mode)
    return x


def model_path(mode, level):
    return OUT / f"story_{mode}_{level}.cbm"


def train(mode, level, threads):
    j = TARGETS.index(level)
    rng = np.random.default_rng(78335)
    x = []
    y = []
    wt = []
    start = time.perf_counter()
    for bid in ids("train"):
        with np.load(stored("train", bid)) as raw:
            scores = raw["label"][:, 3 * j : 3 * j + 3]
            valid = np.flatnonzero(np.isfinite(scores).all(1))
            if not len(valid):
                continue
            index = np.sort(rng.choice(valid, min(1800, len(valid)), replace=False))
            x.append(matrix(raw, mode)[index])
            y.append(scores[index])
            weight = np.sqrt(np.clip(raw["cost"][index], 1, 60))
            wt.append(weight / weight.sum())
    x = np.ascontiguousarray(np.vstack(x), "f")
    y = np.vstack(y).astype("d")
    scales = y.std(0)
    weight = np.concatenate(wt)
    fit = CatBoostRegressor(
        loss_function="MultiRMSE",
        iterations=270,
        learning_rate=0.087,
        depth=6,
        l2_leaf_reg=6.0,
        random_seed=145,
        thread_count=threads,
        allow_writing_files=False,
        verbose=90,
    )
    fit.fit(x, y / scales, sample_weight=weight / weight.mean())
    path = model_path(mode, level)
    fit.save_model(str(path))
    np.save(path.with_suffix(".npy"), scales)
    report = dict(
        method=mode,
        level=level,
        rows=len(x),
        features=x.shape[1],
        seconds=time.perf_counter() - start,
        bytes=path.stat().st_size + path.with_suffix(".npy").stat().st_size,
    )
    print(report, flush=True)
    return report


class Forecast:
    def __init__(self, mode):
        self.mode = mode
        self.models = []
        for k in TARGETS:
            path = model_path(mode, k)
            self.models.append(
                (CatBoostRegressor().load_model(str(path)), np.load(path.with_suffix(".npy")))
            )

    def predict(self, raw):
        x = matrix(raw, self.mode)
        return np.column_stack([m.predict(x, thread_count=1) * s for m, s in self.models])


def predict(part):
    scores = {m: Forecast(m) for m in MODES}
    records = []
    for bid in ids(part):
        with np.load(stored(part, bid)) as a:
            predictions = {}
            for key, est in scores.items():
                t = time.perf_counter()
                predictions[key] = est.predict(a)
                records.append(
                    dict(
                        book=bid,
                        method=key,
                        n=len(predictions[key]),
                        seconds=time.perf_counter() - t,
                    )
                )
        np.savez(HOME / f"{part}-{bid}-forecast.npz", **predictions)
    write(f"story_predictions_{part}", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("steps", nargs="+", choices=["train", "val", "test"])
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    for step in a.steps:
        if step == "train":
            write("story_train", [train(m, k, a.threads) for m in MODES for k in TARGETS])
        else:
            predict(step)
