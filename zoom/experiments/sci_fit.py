"""The only fit data for the overview rankers are held in the learn split."""

import time

import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor

from src.data import CACHE, OUT
from src.overview import document_features, training_targets

from .scidata import load


def fit():
    p = CACHE / "sci-xy.npz"
    if not p.exists():
        a, b, c, d = [], [], [], []
        for n, r in enumerate(load("learn")):
            f = document_features(r["sentences"], r["title"])
            x, y = training_targets(f, r["targets"])
            a.append(f["sent_x"])
            b.append(f["word_x"])
            c.append(x)
            d.append(y)
            if n % 50 == 0:
                print(n, flush=True)
        np.savez(p, s=np.vstack(a), w=np.vstack(b), ys=np.vstack(c), yw=np.vstack(d))
    ds = np.load(p)
    for tag in ["s", "w"]:
        for j in range(3):
            dst = OUT / f"sci-{tag}{j}.cbm"
            if dst.exists():
                continue
            t = time.perf_counter()
            cls = CatBoostRegressor if tag == "s" else CatBoostClassifier
            model = cls(
                iterations=210,
                depth=6,
                learning_rate=0.13,
                random_seed=515,
                thread_count=3,
                allow_writing_files=False,
                verbose=False,
            )
            model.fit(ds[tag], ds["y" + tag][:, j])
            model.save_model(str(dst))
            print(tag, j, ds[tag].shape, time.perf_counter() - t, flush=True)


if __name__ == "__main__":
    fit()
