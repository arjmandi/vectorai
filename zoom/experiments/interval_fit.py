"""Estimate joint offsets conditional on a fully contained quote, using older books only."""

import sys
import time

import numpy as np
from catboost import CatBoostClassifier

from src.data import CACHE, OUT

from .common import write
from .relic_fit import Panel

OFFSETS = np.array([(o, length) for length in range(1, 6) for o in range(6 - length)])


def fit():
    p = Panel("train")
    left = np.minimum(p.n[:, None] - 5, np.maximum(p.ids - 2, 0))
    y = p.outcome(p.ids, 5)[0]
    offset = (p.start[:, None] - left)[y]
    length = (p.end - p.start)[np.nonzero(y)[0]]
    classes = (OFFSETS[None, :, 0] == offset[:, None]) & (OFFSETS[None, :, 1] == length[:, None])
    assert (classes.sum(1) == 1).all()
    freq = np.bincount(p.end - p.start, minlength=6)[1:] / len(p.i)
    np.save(OUT / "interval_prior.npy", freq)
    t0 = time.perf_counter()
    model = CatBoostClassifier(
        iterations=210,
        depth=6,
        learning_rate=0.13,
        loss_function="MultiClass",
        random_seed=5321,
        thread_count=3,
        allow_writing_files=False,
        verbose=50,
    )
    model.fit(p.x[y], classes.argmax(1))
    elapsed = time.perf_counter() - t0
    model.save_model(str(OUT / "intervals.cbm"))
    print("trained", len(classes), round(elapsed, 3), flush=True)
    write(
        "interval_fit",
        [
            dict(begin=int(o), length=int(length), positives=int(z), train_s=elapsed)
            for (o, length), z in zip(OFFSETS, classes.sum(0), strict=True)
        ],
    )


def score(name):
    p = Panel(name)
    m = CatBoostClassifier().load_model(str(OUT / "intervals.cbm"))
    t0 = time.perf_counter()
    y = m.predict_proba(p.x.reshape(-1, p.x.shape[-1]), thread_count=3).reshape((*p.ids.shape, 15))
    assert np.isfinite(y).all() and np.allclose(y.sum(2), 1.0)
    np.savez(CACHE / f"intervals_{name}.npz", rows=p.rows, values=y.astype("f"))
    print(name, y.shape, time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "fit":
            fit()
        elif job in {"test", "val"}:
            score(job)
        else:
            raise ValueError(job)
