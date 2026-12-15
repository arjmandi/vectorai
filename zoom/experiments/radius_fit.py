"""Fit estimators of newly supplied tuples, best available credit and paid reply strength."""

import sys
import time

import numpy as np
from catboost import CatBoostClassifier

from src.data import OUT
from src.radius import ALL, FACTOR, FINAL, Offer
from src.rank_motion import observed
from src.recovery import Context, begin, norm

from .common import write
from .value_read import Calls

SAVE = OUT / "radius"


def restore(key):
    if key not in ALL:
        raise ValueError("Unknown estimator")
    return CatBoostClassifier().load_model(str(SAVE / (key + ".cbm")))


def episodes(t):
    c = Context(t.a)
    full = t.raw[:, :, 3, :5]
    scores = c.a["prior"] + 1.5 * norm(full)
    win = np.argmax(scores, axis=1)
    mass = observed(scores, 2 * c.a["head"][:, :, 2])[0][:, :, 1, 0]
    np.testing.assert_allclose(mass.sum(1), 1)
    weight = (t.answers[:, :, :, 1].astype(float) + 0.25) / 1.25

    def provide(i, j, w):
        return t.raw[i, j, w - 1, :5]

    r, h = c.r, c.first
    for level in range(5):
        widths = c.literal(np.full(c.n, level, "i"))
        first = begin(c, widths, provide)
        a = Offer(c, widths, first)
        copy = (first[:, :2] == full[r, h, :2]).all(1)
        opener = weight[r, h, widths]
        i, j, f = np.nonzero(a.valid)
        width = f + 1
        replies = provide(i, j, width)
        same = (replies[:, :2] == full[i, j, :2]).all(1)
        revisiting = j == h[i]
        not_yet = ~(revisiting & copy[i])
        need = not_yet & (win[i] == j)
        path = not_yet * mass[i, j]
        hit = t.gold[i, j]
        credit = weight[i, j, width]
        gain = np.maximum(credit - opener[i] * revisiting, 0.0)
        x = a.basis(i, j, width)
        before = a.terminal(r, h, widths, first, True)
        after = a.terminal(i, j, width, replies, False)
        if (revisiting & (width <= widths[i])).any() or not same[f == 3].all():
            raise ValueError("Inconsistent action")
        target = {
            "admit": (same, need * (width != 4)),
            "flow": (same, path * (width != 4)),
            "credit": (gain, hit),
            "joint": (need & same, None),
            "path_joint": (path * same, None),
            "gain": (gain * hit, None),
            "naive": (credit * hit, None),
            "deliver": (np.r_[opener * t.gold[r, h], credit * hit], None),
            "copy": (np.r_[(win == h) & copy, (win[i] == j) & same], None),
        }
        yield x, np.vstack([before, after]), target


def train(name, x, y, w):
    if w is not None:
        selected = w > 0
        x, y, w = x[selected], y[selected], w[selected].astype(float)
    if not (np.isfinite(x).all() and len(x) == len(y) and 0 <= y.min() < y.max() <= 1.00000001):
        raise ValueError("Training table corrupted")
    y = np.clip(y.astype(float), 0, 1)
    p = SAVE / (name + ".cbm")
    t = time.perf_counter()
    model = CatBoostClassifier(
        iterations=192,
        depth=5,
        learning_rate=0.075,
        l2_leaf_reg=4.0,
        border_count=64,
        random_seed=8849,
        thread_count=2,
        loss_function="CrossEntropy",
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(x, y, sample_weight=w)
    seconds = time.perf_counter() - t
    model.save_model(str(p))
    before = model.predict(x[:40], prediction_type="RawFormulaVal", thread_count=2)
    after = restore(name).predict(x[:40], prediction_type="RawFormulaVal", thread_count=2)
    np.testing.assert_array_equal(before, after)
    print(name, len(y), round(np.average(y, weights=w), 7), round(seconds, 2), flush=True)
    return dict(
        model=name,
        rows=len(x),
        features=x.shape[1],
        weight=w.sum() if w is not None else len(x),
        mean=np.average(y, weights=w),
        bytes=p.stat().st_size,
        seconds=seconds,
    )


def run():
    SAVE.mkdir(exist_ok=True)
    t = Calls("tune")
    if t.n != 3072:
        raise ValueError("Unexpected training panel")
    seen = []
    for final in [False, True]:
        features = []
        response = []
        for x, z, table in episodes(t):
            features.append(z if final else x)
            response.append(table)
        del x, z
        data = np.vstack(features)
        del features
        for name in ALL:
            if (name in FINAL) != final:
                continue
            y = np.concatenate([q[name][0] for q in response])
            w = np.concatenate([q[name][1] for q in response]) if name in FACTOR else None
            seen.append(train(name, data, y, w))
        del data
    write("radius_fit", seen)


if __name__ == "__main__":
    if sys.argv[1:] != ["train"]:
        raise ValueError("Use train")
    run()
