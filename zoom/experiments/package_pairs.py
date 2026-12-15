"""Pair scoring for mixed narrative proposals. No answer or assigned chain length in features."""

import sys
import time

import numpy as np
from catboost import CatBoostClassifier

from src.connection_sets import pair_inputs

from .common import write
from .hop_data import HOME, chapter, titles
from .hop_features import signals
from .hop_fit import fit, gather, predicted, target


def design(j):
    x = signals(j)
    ids, score = predicted("local", j)
    assert np.array_equal(ids, x["full"])
    with np.load(HOME / f"topic-mixed-{j}.npz") as f:
        topic = gather(f["features"], ids)
        keys = f["keys"]
        weights = f["weights"]
    with np.load(HOME / f"bge-{j}.npz") as f:
        d = f["d"]
    with np.load(HOME / f"colbert-{j}.npz") as f:
        tokens = gather(f["tokens"], ids)
    return pair_inputs(chapter(j), x, ids, score, topic, tokens, d, keys, weights)


def train():
    rows = []
    features = []
    labels = []
    start = time.perf_counter()
    for j in titles("train"):
        a, head = design(j)
        idx = signals(j)["full"]
        y = gather(target(j, signals(j)["bm"].shape[1]), idx)
        i, k = np.triu_indices(idx.shape[1], 1)
        p = y[:, i] + y[:, k]
        rng = np.random.default_rng(815 + j)
        chosen = (p >= 1) | (rng.random(p.shape) < 0.07)
        z = a[chosen]
        b = (p[chosen] == 2).astype("i1")
        features.append(z)
        labels.append(b)
        row = dict(
            book=j,
            selected=len(b),
            single=int((p == 1).sum()),
            positive=int(b.sum()),
            all_pairs=p.size,
            unary=head,
            columns=z.shape[1],
        )
        print(
            "examples", j, len(b), int(b.sum()), round(time.perf_counter() - start, 1), flush=True
        )
        rows.append(row)
    write("hop_pairs_fit", rows)
    x, y = np.concatenate(features), np.concatenate(labels)
    for mode, width in [("basic", head), ("links", x.shape[1])]:
        model = fit(x[:, :width], y, iters=180, seed=182)
        model.save_model(str(HOME / f"affinity-{mode}.cbm"))
        print("trained", mode, width, round(time.perf_counter() - start, 1), flush=True)


def apply():
    models = {
        k: CatBoostClassifier().load_model(str(HOME / f"affinity-{k}.cbm"))
        for k in ("basic", "links")
    }
    rows = []
    for j in titles("val") + titles("test"):
        start = time.perf_counter()
        a, head = design(j)
        mid = time.perf_counter()
        idx = signals(j)["full"]
        out = {}
        for name, model in models.items():
            w = head if name == "basic" else a.shape[2]
            s = model.predict(
                a[:, :, :w].reshape(-1, w), prediction_type="RawFormulaVal", thread_count=2
            )
            out[name] = s.reshape(a.shape[:2])
        np.savez(HOME / f"pairs-{j}.npz", ids=idx, **out)
        elapsed = time.perf_counter() - mid
        rows.append(dict(book=j, n=len(idx), features=mid - start, seconds=elapsed))
        print("scored", j, round(mid - start, 2), round(elapsed, 2), flush=True)
        write("hop_pairs_cost", rows)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        {"train": train, "apply": apply}[job]()
