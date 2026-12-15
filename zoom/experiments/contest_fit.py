"""Joint strength and source-address agreement. No QA references enter the training examples."""

from time import perf_counter as clock

import numpy as np
from catboost import CatBoostClassifier

from src.contest import outcome, variables
from src.data import OUT

from .common import write
from .value_data import archive

MODEL = OUT / "contest.cbm"
GRID = OUT / "contest.npy"


def read():
    return CatBoostClassifier().load_model(str(MODEL)), np.load(GRID)


def predict(net, x):
    p = net.predict_proba(x, thread_count=2)
    y = np.zeros((len(p), 48))
    y[:, net.classes_.astype(int)] = p
    return y.reshape(len(p), 16, 3)


def learn():
    with np.load(archive("tune", "input")) as f, np.load(archive("tune", "paid")) as h:
        a = dict(f)
        cat, z = outcome(a, h["replies"])
    v = variables(a)
    x = v.reshape(-1, v.shape[-1])
    slot = cat // 3
    centers = np.linspace(-18, 18, 17)[:-1] + 1.125
    for j in np.unique(slot):
        centers[j] = z[slot == j].mean()
    assert x.shape[0] == cat.size and np.diff(centers).min() > 0
    np.save(GRID, centers)
    model = CatBoostClassifier(
        iterations=164,
        depth=5,
        learning_rate=0.13,
        loss_function="MultiClass",
        random_seed=37049,
        border_count=64,
        l2_leaf_reg=4.0,
        verbose=25,
        allow_writing_files=False,
        thread_count=2,
    )
    t = clock()
    model.fit(x, cat.ravel())
    spent = clock() - t
    model.save_model(str(MODEL))
    v = predict(model, x)
    y = predict(read()[0], x)
    np.testing.assert_allclose(y, v, atol=2e-8, rtol=0.0)
    loss = -np.log(y.reshape(-1, 48)[np.arange(cat.size), cat.ravel()])
    print("seconds", round(spent, 2), loss.mean(), flush=True)
    write(
        "contest_fit",
        [
            dict(
                questions=len(a["rows"]),
                n=len(x),
                inputs=x.shape[1],
                bins=16,
                classes=len(model.classes_),
                bytes=MODEL.stat().st_size,
                seconds=spent,
                agreement=(cat % 3 == 2).mean(),
                nll=loss.mean(),
            )
        ],
    )


if __name__ == "__main__":
    learn()
