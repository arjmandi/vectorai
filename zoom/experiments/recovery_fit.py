"""Training targets for high-value re-reads on the training-side tune sample only."""

import sys
import time

import numpy as np
from catboost import CatBoostClassifier

from src.data import OUT
from src.rank_motion import observed
from src.recovery import OPEN, TARGETS, Context, begin, norm, predict

from .common import write
from .value_read import Calls

SAVE = OUT / "recovery"


def restore(key):
    if key not in (*OPEN, *TARGETS):
        raise ValueError("Check approach")
    return CatBoostClassifier().load_model(str(SAVE / (key + ".cbm")))


def fit():
    c = Calls("tune")
    a = c.a
    x = Context(a)
    r, j = x.r, x.first
    full = c.raw[:, :, 3, :5]
    score = a["prior"] + 1.5 * norm(full)
    win = np.argmax(score, axis=1)
    target = win[:, None] == np.arange(x.m)
    mass = observed(score, 2 * a["head"][:, :, 2])[0][:, :, 1, 0]
    np.testing.assert_allclose(mass.sum(1), 1)
    answer = full[r, j, :2]
    targets = {k: [] for k in (*OPEN, *TARGETS)}
    features = {"open": [], "paid": [], "without": []}

    def read(i, h, w):
        return c.raw[i, h, w - 1, :5]

    for h in range(5):
        widths = x.literal(np.full(x.n, h, "i"))
        y = begin(x, widths, read)
        copy = np.all(y[:, :2] == answer, axis=1)
        features["open"].append(x.open_features(widths))
        features["paid"].append(x.inputs(widths, y))
        features["without"].append(x.inputs(widths))
        targets["tuple"].append((copy & (win == j)).astype(float))
        targets["local"].append(copy.astype(float))
        targets["answer"].append(c.answers[r, j, widths, 1])
        new = np.ones_like(target, bool)
        new[r, j] = ~copy
        for key, z in [
            ("need", target * new),
            ("path", mass * new),
            ("without", target * new),
            ("source", c.gold),
            ("repair", c.gold * new),
        ]:
            targets[key].append(z.ravel())
    SAVE.mkdir(exist_ok=True)
    records = []
    features = {key: np.concatenate(f) for key, f in features.items()}
    for key in (*OPEN, *TARGETS):
        z = np.clip(np.concatenate(targets[key]), 0, 1)
        t = features["open" if key in OPEN else ("without" if key == "without" else "paid")]
        if not (len(z) == len(t) and np.isfinite(t).all() and 0 < z.mean() < 1):
            raise ValueError(key)
        learner = CatBoostClassifier(
            iterations=168,
            depth=5,
            learning_rate=0.087,
            border_count=64,
            l2_leaf_reg=4.0,
            thread_count=2,
            loss_function="CrossEntropy",
            random_seed=42619,
            allow_writing_files=False,
            verbose=False,
        )
        start = time.perf_counter()
        learner.fit(t, z)
        seconds = time.perf_counter() - start
        p = SAVE / (key + ".cbm")
        learner.save_model(str(p))
        np.testing.assert_array_equal(predict(learner, t[:100]), predict(restore(key), t[:100]))
        records.append(
            dict(
                kind=key,
                rows=len(t),
                columns=t.shape[1],
                fraction=z.mean(),
                seconds=seconds,
                bytes=p.stat().st_size,
            )
        )
        print(key, t.shape, round(z.mean(), 6), round(seconds, 3), flush=True)
    write("recovery_fit", records)


if __name__ == "__main__":
    if sys.argv[1:] != ["train"]:
        raise ValueError("Use train")
    fit()
