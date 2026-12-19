"""Learn which clues are likely to recur at different sources, without assuming a topic is known."""

import sys
import time

import numpy as np
from catboost import CatBoostClassifier

from src.motifs import summary

from .common import write
from .motif_data import HOME, SAVE, fit_data, location
from .volume_data import titles

HEADS = ("common", "related", "count")
K = 4


def checkpoint(fold, name):
    return SAVE / f"{name}-{fold}.cbm"


def prediction(j):
    return HOME / f"forecasts-{j}.npz"


def question_info(d):
    x = d["features"]
    return np.column_stack(
        [
            np.stack([summary(t) for t in d["logits"]]),
            x[:, 0, 36:43],
            x[:, :5, :38].reshape(len(x), -1),
            x[:, :8, -44:].mean(1),
            x[:, :8, -44:].max(1),
        ]
    )


def training(j):
    if j not in titles("train"):
        raise ValueError("This title is not in the fit")
    with np.load(location(j)) as v, np.load(fit_data(j)) as y:
        i = y["loc"]
        x = v["features"][i]
        include = (y["k"] > 1)[:, None] & v["present"][i]
        return dict(
            x=x[include],
            common=y["shared"][include].astype("i"),
            related=y["related"][include].astype("i"),
            count=y["k"].astype("i"),
            request=question_info(v)[i],
        )


def train(fold, data):
    groups = [t for j, t in data.items() if j % K != fold]
    a = time.perf_counter()
    combo = {k: np.concatenate([t[k] for t in groups]) for k in groups[0]}
    load = time.perf_counter() - a
    log = []
    for i, name in enumerate(HEADS):
        t = time.perf_counter()
        x = combo["request" if name == "count" else "x"]
        y = combo[name]
        model = CatBoostClassifier(
            iterations=200 if name != "count" else 125,
            learning_rate=0.085,
            depth=6 if name != "count" else 5,
            random_seed=78512 + i,
            verbose=False,
            allow_writing_files=False,
            border_count=72,
            l2_leaf_reg=6.0,
            thread_count=2,
        )
        model.fit(x, y)
        if name == "count":
            np.testing.assert_array_equal(model.classes_, np.arange(1, 5))
        elif tuple(model.classes_) != (0, 1):
            raise ArithmeticError("Invalid binary target")
        now = time.perf_counter()
        p = checkpoint(fold, name)
        model.save_model(str(p))
        log.append(
            dict(
                fold=fold,
                head=name,
                n=len(y),
                features=x.shape[1],
                labels=y.sum(),
                join=load if i == 0 else 0.0,
                fit=now - t,
                save=time.perf_counter() - now,
                bytes=p.stat().st_size,
            )
        )
    return log


def predict(fold, books):
    start = time.perf_counter()
    models = {name: CatBoostClassifier().load_model(str(checkpoint(fold, name))) for name in HEADS}
    init = time.perf_counter() - start
    for j in books:
        if j in titles("train") and j % K != fold:
            raise ValueError("Training input must be scored out of fold")
        t = time.perf_counter()
        with np.load(location(j)) as v:
            x = v["features"]
            q = question_info(v)
            old = v["present"]
        a = time.perf_counter()
        forecast = {}
        for name in HEADS:
            if name == "count":
                forecast[name] = models[name].predict_proba(q, thread_count=1).astype("f")
            else:
                z = models[name].predict(
                    x.reshape(-1, x.shape[2]), prediction_type="RawFormulaVal", thread_count=1
                )
                forecast[name] = np.where(old, z.reshape(x.shape[:2]), -80).astype("f")
        if not all(np.isfinite(v).all() for v in forecast.values()):
            raise ArithmeticError("Check motif forecasts")
        now = time.perf_counter()
        p = prediction(j)
        np.savez(p, **forecast)
        yield dict(
            book=j,
            fold=fold,
            n=len(q),
            weights=init if j == books[0] else 0.0,
            load=a - t,
            compute=now - a,
            save=time.perf_counter() - now,
            bytes=p.stat().st_size,
        )


def fit():
    SAVE.mkdir(exist_ok=True)
    data = {j: training(j) for j in titles("train")}
    stats = []
    predictions = []
    for k in [-1, 0, 1, 2, 3]:
        result = train(k, data)
        stats.extend(result)
        write("motif_fit", stats)
        print(k, round(sum(x["fit"] for x in result), 2), flush=True)
        if k != -1:
            predictions.extend(predict(k, [j for j in data if j % K == k]))
            write("motif_predict_train", predictions)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "train":
            fit()
        else:
            write(f"motif_predict_{job}", list(predict(-1, titles(job))))
