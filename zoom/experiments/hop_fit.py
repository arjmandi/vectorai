"""Train only on the 16 development titles. Each downstream train feature excludes its book."""

import sys
import time

import numpy as np
from catboost import CatBoostClassifier

from src.novel_hops import features, standard

from .common import write
from .hop_data import HOME, chapter, labels, titles
from .hop_features import DEPTH, signals

MODES = ("lex", "basic", "local", "once", "flow", "scrambled")


def gather(x, idx):
    return x[np.arange(len(idx))[:, None], idx]


def candidates(x, mode):
    if mode == "lex":
        s = standard(x["tfidf"]) + standard(x["bm"])
        return np.argsort(-s, axis=1, kind="stable")[:, :DEPTH]
    return x["full"]


def target(j, width):
    assert j in titles("train")
    y = labels(j)["target"]
    res = np.zeros((len(y), width), "i1")
    for row, idx in zip(res, y, strict=True):
        row[idx] = 1
    return res


def design(j, mode):
    source = chapter(j)
    x = signals(j)
    idx = candidates(x, mode)
    tok = None
    if mode not in ("lex", "basic"):
        with np.load(HOME / f"colbert-{j}.npz") as f:
            tok = f["tokens"]
    a = gather(features(source, x, tok, mode), idx)
    return idx, a.reshape(idx.size, -1), len(source["docs"])


def fit(a, y, iters=220, seed=706):
    model = CatBoostClassifier(
        iterations=iters,
        depth=6,
        learning_rate=0.075,
        l2_leaf_reg=4,
        thread_count=2,
        verbose=False,
        random_seed=seed,
        allow_writing_files=False,
        border_count=96,
    )
    model.fit(a, y)
    return model


def predicted(mode, j):
    with np.load(HOME / f"pred-{mode}-{j}.npz") as x:
        return x["ids"], x["score"]


def save(j, mode, idx, a, model):
    r = model.predict(a, prediction_type="RawFormulaVal", thread_count=2)
    np.savez(HOME / f"pred-{mode}-{j}.npz", ids=idx, score=r.reshape(idx.shape))


def train(mode):
    train = titles("train")
    start = time.perf_counter()
    data = {}
    y = {}
    for j in train:
        idx, a, w = design(j, mode)
        data[j] = (idx, a)
        y[j] = gather(target(j, w), idx).ravel()
    meta = []
    for omit in (-1, 0, 1, 2, 3):
        keep = [j for j in train if j % 4 != omit]
        a = np.vstack([data[j][1] for j in keep])
        b = np.concatenate([y[j] for j in keep])
        s = time.perf_counter()
        model = fit(a, b)
        elapsed = time.perf_counter() - s
        if omit < 0:
            model.save_model(str(HOME / f"{mode}.cbm"))
            for j in titles("val") + titles("test"):
                idx, h, _ = design(j, mode)
                save(j, mode, idx, h, model)
        else:
            for j in train:
                if j % 4 == omit:
                    save(j, mode, *data[j], model)
        meta.append(
            dict(
                mode=mode,
                excluded=omit,
                titles=len(keep),
                n=len(b),
                pos=int(b.sum()),
                columns=a.shape[1],
                fit=elapsed,
                total=time.perf_counter() - start,
            )
        )
        print(mode, omit, len(b), round(elapsed, 2), round(meta[-1]["total"], 2), flush=True)
    write(f"hop_fit_{mode}", meta)


if __name__ == "__main__":
    for m in sys.argv[1:] or MODES:
        train(m)
