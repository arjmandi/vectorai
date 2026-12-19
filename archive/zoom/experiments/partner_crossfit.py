"""Train partner inputs with five wholly disjoint groups of documents."""

import numpy as np
from catboost import CatBoostClassifier

from src.checklist_multi import features, load_multi
from src.checklists import HOME, multirc


def run():
    data = multirc("train")
    requests = [r for r, _ in data]
    inputs, _ = load_multi(requests, "train")
    ids = sorted({q.fingerprint for q in requests})
    fold = {k: i % 5 for i, k in enumerate(ids)}
    x, y, groups = [], [], []
    for (req, key), neural in zip(data, inputs, strict=True):
        a = features(req, *neural)[0]
        x.append(a.reshape(-1, a.shape[-1]))
        y.append(key.marked(len(req.parts)).ravel().astype("i"))
        groups.append(np.full(y[-1].shape, fold[req.fingerprint], "i"))
    x = np.concatenate(x)
    y = np.concatenate(y)
    groups = np.concatenate(groups)
    prob = np.full(len(x), np.nan)
    for t in range(5):
        val = groups == t
        net = CatBoostClassifier(
            depth=6,
            iterations=400,
            learning_rate=0.06,
            random_seed=4281,
            loss_function="Logloss",
            thread_count=2,
            allow_writing_files=False,
            verbose=False,
        )
        net.fit(x[~val], y[~val])
        prob[val] = net.predict_proba(x[val], thread_count=2)[:, 1]
        print(t, val.sum(), np.square(prob[val] - y[val]).mean(), flush=True)
    if not np.isfinite(prob).all():
        raise ValueError("Missing out-of-fold predictions")
    np.savez(
        HOME / "partners-train.npz",
        p=prob.clip(1e-7, 1 - 1e-7),
        fold=groups,
        inputs=np.array([r.fingerprint for r in requests]),
    )


if __name__ == "__main__":
    run()
