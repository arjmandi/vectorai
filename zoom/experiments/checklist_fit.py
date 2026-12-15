"""Freeze the three evidence estimators for the two transfer sets."""

from time import perf_counter

import numpy as np
from catboost import CatBoostClassifier

from src.checklist_cuad import features as block_features
from src.checklist_multi import features, load_multi
from src.checklists import HOME, cuad, multirc

from .common import write


def train(name, x, y, steps, rate, seed, weight=None):
    net = CatBoostClassifier(
        depth=6,
        iterations=steps,
        learning_rate=rate,
        loss_function="Logloss",
        random_seed=seed,
        thread_count=2,
        allow_writing_files=False,
        verbose=False,
    )
    x = np.concatenate(x)
    y = np.concatenate(y)
    if weight is not None:
        weight = np.concatenate(weight).astype("f8")
        weight /= weight.mean()
    start = perf_counter()
    net.fit(x, y, sample_weight=weight)
    seconds = perf_counter() - start
    path = HOME / f"{name}.cbm"
    net.save_model(path)
    print(name, len(x), x.shape[1], int(y.sum()), round(seconds, 3), flush=True)
    return dict(
        name=name,
        rows=len(y),
        positive=int(y.sum()),
        features=x.shape[1],
        steps=steps,
        rate=rate,
        seed=seed,
        seconds=seconds,
        bytes=path.stat().st_size,
    )


def predict(name):
    net = CatBoostClassifier().load_model(HOME / f"{name}.cbm")

    def read(x):
        a = x.reshape(-1, x.shape[-1])
        p = net.predict_proba(a, thread_count=2)[:, 1]
        return p.clip(1e-7, 1 - 1e-7).reshape(x.shape[:-1])

    return read


def multi():
    data = multirc("train")
    inputs, receipt = load_multi([q for q, _ in data], "train")
    write("checklist_train_encoding", [receipt])
    gold = [k.marked(len(r.parts)).ravel().astype("i") for r, k in data]
    for name in ("both", "shared"):
        x = []
        for (r, _), (doc, ask, cross) in zip(data, inputs, strict=True):
            f = features(r, doc, ask, cross if name == "both" else None)[0]
            x.append(f.reshape(-1, f.shape[-1]))
        yield train(name, x, gold, 400, 0.06, 4281)


def legal():
    x, y, weight = [], [], []
    rng = np.random.default_rng(4169)
    for req, key in cuad("train"):
        f, offered = block_features(req)
        marked = key.marked(len(req.parts))
        priority = offered | marked
        keep = priority | (rng.integers(40, size=req.shape) == 0)
        x.append(f[keep])
        y.append(marked[keep].astype("i"))
        weight.append(np.where(priority[keep], 1, 40))
    return train("cuad", x, y, 300, 0.07, 4282, weight)


if __name__ == "__main__":
    write("checklist_fit", [legal(), *multi()])
