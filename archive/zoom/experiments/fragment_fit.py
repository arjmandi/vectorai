"""Direct and equal-review controls for the granularity study."""

import argparse
import time

import numpy as np
from catboost import CatBoostClassifier

from src.fragment_rank import marks, sample, supplement

from .common import write
from .fragment_design import ROOT, cache
from .hop_data import titles
from .path_design import location
from .topic_rank import feature_block
from .volume_data import BASE, gold

CROSS = ("start", "full", "full_both")
FIGURES = (
    "old",
    "start",
    "query",
    "doc",
    "parts",
    "full",
    "start_small",
    "start_large",
    "start_both",
    "full_small",
    "full_large",
    "full_both",
    "parts_both",
)
PORTS = {"small": ("ettin",), "large": ("ettin400",), "both": ("ettin", "ettin400")}
EXTRAS = {
    "old": (),
    "start": (),
    "doc": ("doc",),
    "query": ("query",),
    "parts": ("query", "doc", "both"),
    "full": ("query", "doc", "both", "field"),
}
SEED = 29576


def model(name, fold=-1):
    return ROOT / f"tree-{name}-{fold}.cbm"


def prediction(name, j):
    return ROOT / f"direct-{name}-{j}.npy"


def rows(j, name, training=False):
    if name not in FIGURES or training and j not in titles("train"):
        raise ValueError("Invalid design request")
    base, *review = name.split("_")
    with np.load(location(j)) as v, np.load(cache(j)) as f:
        ids = f["ids"]
        assert np.array_equal(ids, v["ids"])
        if training:
            align, label, count = marks(gold(j), ids)
            r, c, w = sample(label, SEED + j)
            ix = (align[r], c)
            stats = (label[r, c].astype("i1"), w.astype("f"), len(count), int(count.sum()))
        else:
            ix = (slice(None), slice(None))
            stats = ()
        blocks = [v["local"][ix]]
        if base != "old":
            blocks.extend(f[k][ix] for k in ("topic", "order", *EXTRAS[base]))
        if review:
            for kind in PORTS[review[0]]:
                with np.load(BASE / f"{kind}-{j}.npz") as s:
                    assert np.array_equal(s["ids"], ids[:, :32])
                    value = s["scores"].astype("f")
                loc = np.broadcast_to(np.arange(32), value.shape)
                blocks.append(supplement(value, ids, feature_block(value, loc))[ix])
        x = np.concatenate(blocks, axis=-1, dtype="f")
        if not np.isfinite(x).all():
            raise ValueError("Invalid design")
        return (x, *stats) if training else x


def make(name, fold, train):
    begin = time.perf_counter()
    a, b, w, q, c = zip(*[train[j] for j in train if j % 4 != fold], strict=True)
    X, Y, W = map(np.concatenate, (a, b, w))
    t = time.perf_counter()
    cb = CatBoostClassifier(
        iterations=240,
        depth=6,
        learning_rate=0.085,
        random_seed=SEED,
        verbose=False,
        allow_writing_files=False,
        border_count=96,
        l2_leaf_reg=6.0,
        thread_count=2,
    ).fit(X, Y, sample_weight=W)
    stop = time.perf_counter()
    cb.save_model(str(model(name, fold)))
    return dict(
        method=name,
        fold=fold,
        questions=sum(q),
        needed=sum(c),
        found=int(Y.sum()),
        samples=len(Y),
        columns=X.shape[1],
        weight=float(W.sum()),
        concatenate=t - begin,
        fit=stop - t,
        save=time.perf_counter() - stop,
        bytes=model(name, fold).stat().st_size,
    )


def predict(name, j, cb):
    t = time.perf_counter()
    x = rows(j, name)
    a = time.perf_counter()
    pred = cb.predict(x.reshape(-1, x.shape[-1]), prediction_type="RawFormulaVal", thread_count=1)
    logits = pred.reshape(x.shape[:2]).astype("f")
    b = time.perf_counter()
    tmp = prediction(name, j).with_suffix(".part.npy")
    np.save(tmp, logits)
    tmp.replace(prediction(name, j))
    return dict(
        book=j, n=len(x), method=name, load=a - t, compute=b - a, save=time.perf_counter() - b
    )


def train(names):
    fit = []
    log = []
    for name in names:
        t = time.perf_counter()
        data = {j: rows(j, name, True) for j in titles("train")}
        started = time.perf_counter()
        for skip in [-1, 0, 1, 2, 3] if name in CROSS else [-1]:
            rec = make(name, skip, data)
            rec["design"] = started - t if skip == -1 else 0.0
            fit.append(rec)
            print(
                name,
                skip,
                rec["found"],
                rec["columns"],
                round(rec["fit"], 2),
                round(time.perf_counter() - t, 2),
                flush=True,
            )
            write("fragment_fit", fit)
            if skip != -1:
                cb = CatBoostClassifier().load_model(str(model(name, skip)))
                for j in titles("train"):
                    if j % 4 == skip:
                        log.append(predict(name, j, cb))
                write("fragment_oof", log)
        del data


def apply(names, part):
    log = []
    for name in names:
        cb = CatBoostClassifier().load_model(str(model(name)))
        for j in titles(part):
            log.append(predict(name, j, cb))
        print(
            part, name, round(sum(r["compute"] for r in log if r["method"] == name), 2), flush=True
        )
        write(f"fragment_predict_{part}", log)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("train", "val", "test"))
    a = p.parse_args()
    if a.part == "train":
        train(FIGURES)
    else:
        apply(FIGURES, a.part)
