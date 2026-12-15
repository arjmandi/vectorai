"""Novel decision only after inspection. Learn projected residual scores on tune."""

import sys
import time

import numpy as np
from catboost import CatBoostClassifier

from src.data import OUT
from src.recovery import Context, norm
from src.rivals import DELTA, RAW, Last, cheap, direct_features, local, sample

from .common import write
from .value_read import Calls

SAVE = OUT / "rivals"
LAWS = ("cheap", "paid")
PREDICTORS = ("solo", "others", "solo_grade", "others_grade")


def restore(k):
    if k not in (*LAWS, *PREDICTORS):
        raise ValueError(k)
    return CatBoostClassifier().load_model(str(SAVE / (k + ".cbm")))


def learn(k, x, y):
    if not (len(x) == len(y) and np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Invalid training")
    categorical = k in LAWS
    model = CatBoostClassifier(
        iterations=132 if categorical else 180,
        depth=5,
        learning_rate=0.11 if categorical else 0.09,
        l2_leaf_reg=4.0,
        thread_count=2,
        random_seed=6838 if categorical else 6839,
        loss_function="MultiClass" if categorical else "CrossEntropy",
        border_count=64,
        allow_writing_files=False,
        verbose=False,
    )
    print("fit", k, x.shape, len(np.unique(y)), flush=True)
    t = time.perf_counter()
    model.fit(x, y)
    seconds = time.perf_counter() - t
    p = SAVE / (k + ".cbm")
    model.save_model(str(p))
    before = model.predict(x[:20], prediction_type="RawFormulaVal", thread_count=2)
    after = restore(k).predict(x[:20], prediction_type="RawFormulaVal", thread_count=2)
    np.testing.assert_array_equal(before, after)
    print("finished", k, round(seconds, 2), flush=True)
    return dict(
        model=k,
        rows=len(x),
        features=x.shape[1],
        mean=float(y.mean()),
        seconds=seconds,
        labels=len(model.classes_),
        bytes=p.stat().st_size,
    )


def law(t, c, paid):
    x = []
    z = []
    match = []
    for high in range(1, 4) if paid else (0,):
        i, j = (
            np.nonzero(c.a["lengths"] > (64, 96, 128)[high - 1])
            if paid
            else np.nonzero(np.ones_like(c.full, bool))
        )
        actual = t.raw[i, j, 3, :5]
        for low in range(max(1, high)):
            older = t.raw[i, j, low - 1, :5] if low else cheap(c, i, j)
            newest = t.raw[i, j, high - 1, :5] if high else older
            h = np.full_like(i, high)
            a = local(c, i, j, np.full_like(i, low), h, older, newest)
            x.append(a)
            step = norm(actual) - (norm(newest) if high else 0.0)
            z.append(step)
            current = (newest[:, :2] == actual[:, :2]).all(1)
            previous = (older[:, :2] == actual[:, :2]).all(1)
            match.append(np.where(current, 1, np.where(previous, 2, 0)))
    z = np.concatenate(z).astype("d")
    edges = DELTA if paid else RAW
    bins = np.searchsorted(edges, z, side="right")
    centers = np.r_[-18, edges, 18]
    centers = (centers[1:] + centers[:-1]) / 2
    for j in np.unique(bins):
        centers[j] = z[bins == j].mean()
    assert np.diff(centers).min() > 0
    return np.vstack(x), 3 * bins + np.concatenate(match), centers


def pairs(t, c, seed):
    data = []
    answer = []
    credit = []
    labels = (c.a["prior"] + 1.5 * norm(t.raw[:, :, 3, :5])).argmax(1)
    target = t.raw[c.r, labels, 3, :2]
    gen = np.random.default_rng(seed)
    size = 0

    def callback(i, j, w):
        return t.raw[i, j, w - 1, :5]

    for w, buy in sample(c, gen, 24):
        seen = Last.acquire(t.a, w, buy, callback)
        ok, rank, width, items = seen.choices()
        x, i, j = direct_features(seen, True)
        y, u, v = direct_features(seen, False)
        size = y.shape[1]
        assert len(y) == ok.sum() and np.array_equal(y, x[:, :size])
        assert np.array_equal(i, u) and np.array_equal(j, v)
        pos = rank[i, j]
        same = (labels[i] == pos) & (items[i, j, :2] == target[i]).all(1)
        grade = (0.25 + t.answers[i, pos, width[i, j], 1].astype(float)) / 1.25 * t.gold[i, pos]
        data.append(x)
        answer.append(same.astype(float))
        credit.append(grade)
    return np.concatenate(data), np.concatenate(answer), np.concatenate(credit), size


def run(which):
    t = Calls("tune")
    if t.n != 3072:
        raise ValueError("Check training panel")
    c = Context(t.a)
    SAVE.mkdir(exist_ok=True)
    reports = []
    if which == "law":
        for key in LAWS:
            x, y, v = law(t, c, key == "paid")
            np.save(SAVE / (key + ".npy"), v)
            reports.append(learn(key, x, y))
            del x, y
    elif which == "direct":
        x, y, q, d = pairs(t, c, 6839)
        for k in PREDICTORS:
            reports.append(
                learn(
                    k,
                    x if k.startswith("others") else np.ascontiguousarray(x[:, :d]),
                    q if k.endswith("_grade") else y,
                )
            )
    else:
        raise ValueError(which)
    write("rivals_fit_" + which, reports)


if __name__ == "__main__":
    for kind in sys.argv[1:]:
        run(kind)
