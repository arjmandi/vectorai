"""Static ranker training using only the training titles. Optional soft targets."""

import argparse
import time

import numpy as np
from catboost import CatBoostClassifier
from scipy.special import expit

from src.dictionary_index import BLOCKS
from src.fragment_rank import marks, sample
from src.whole_rank import calc

from .common import write
from .dictionary_data import FOLDER, STORE, read
from .fragment_design import cache
from .fragment_fit import prediction
from .hop_data import titles
from .volume_data import gold

BASIC = ("static", "feedback")
GROUPS = {
    "table": ("static",),
    "topic": BASIC,
    "step": (*BASIC, "first"),
    "rotation": (*BASIC, "first", "rotation"),
    "heat": (*BASIC, "heat"),
    "cycles": (*BASIC, "first", "rotation", "heat"),
    "short": (*BASIC, "short"),
    "direct": (*BASIC, "first", "rotation", "short"),
    "dual": (*BASIC, "heat", "short"),
    "rich": BLOCKS,
}
for name in ("topic", "heat", "short", "direct", "dual", "rich"):
    GROUPS["soft_" + name] = GROUPS[name]
SEED = 1431


def model(name, fold=-1):
    return FOLDER / f"{name}_fold{fold}.cbm"


def score(name, j):
    return STORE / f"{name}_{j}.npy"


def train_data(j):
    if j not in titles("train"):
        raise ValueError("Training only")
    z = read(j)
    valid, y, counts = marks(gold(j), z.ids)
    a, b, w = sample(y, SEED + j)
    ix = valid[a], b
    actual = y[a, b].astype("f")
    with np.load(cache(j)) as v:
        ids = v["ids"]
    probs = expit(np.load(prediction("full", j)))
    if ids.shape != probs.shape or len(z.ids) != len(probs):
        raise ValueError("Wrong teacher")
    width = 1 + int(max(ids.max(), z.ids.max()))
    grid = np.full((len(ids), width), -1.0, "f")
    grid[np.arange(len(ids))[:, None], ids] = probs
    soft = grid[ix[0], z.ids[ix]]
    blend = np.where(soft < 0, actual, 0.5 * (actual + soft))
    return dict(
        blocks={k: x[ix] for k, x in z.raw.items()},
        w=w.astype("f"),
        target=actual,
        soft=blend,
        common=(soft >= 0).sum(),
        n=len(counts),
        count=counts.sum(),
    )


def fit(data, name, fold):
    start = time.perf_counter()
    blend = name.startswith("soft_")
    rows = [v for j, v in data.items() if j % 4 != fold]
    fields = GROUPS[name]
    x = np.concatenate([np.column_stack([r["blocks"][k] for k in fields]) for r in rows]).astype(
        "f"
    )
    w = np.concatenate([r["w"] for r in rows])
    y = np.concatenate([r["soft" if blend else "target"] for r in rows])
    m = CatBoostClassifier(
        loss_function="CrossEntropy" if blend else "Logloss",
        iterations=240,
        depth=6,
        border_count=96,
        learning_rate=0.085,
        l2_leaf_reg=6.0,
        random_seed=SEED,
        thread_count=2,
        verbose=False,
        allow_writing_files=False,
    )
    m.fit(x, y, sample_weight=w)
    file = model(name, fold)
    m.save_model(str(file))
    log = dict(
        name=name,
        fold=fold,
        columns=x.shape[-1],
        soft=blend,
        n=sum(r["n"] for r in rows),
        total=sum(r["count"] for r in rows),
        available=sum(r["target"].sum() for r in rows),
        count=len(y),
        overlap=sum(int(r["common"]) for r in rows),
        weight=w.sum(),
        size=file.stat().st_size,
        seconds=time.perf_counter() - start,
    )
    print(name, fold, len(x), log["available"], round(log["seconds"], 3), flush=True)
    return log


def train(names, folds=False):
    data = {j: train_data(j) for j in titles("train")}
    rows = []
    for name in names:
        for fold in range(4) if folds else [-1]:
            rows.append(fit(data, name, fold))
            write("dictionary_folds" if folds else "dictionary_fit", rows)


def predict(names, part):
    models = {}
    results = []
    for j in titles(part):
        listing = read(j)
        fold = j % 4 if part == "train" else -1
        for name in names:
            key = name, fold
            if key not in models:
                models[key] = CatBoostClassifier().load_model(str(model(name, fold)))
            t = time.perf_counter()
            surface = calc(models[key], listing.features(GROUPS[name]))
            assert np.isfinite(surface).all()
            elapsed = time.perf_counter() - t
            np.save(score(name, j), surface)
            results.append(dict(book=j, name=name, fold=fold, n=len(surface), seconds=elapsed))
        print(j, len(listing.ids), flush=True)
    write("dictionary_prediction_" + part, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["fit", "train", "val", "test", "folds"])
    p.add_argument("--names", nargs="+", default=list(GROUPS))
    args = p.parse_args()
    FOLDER.mkdir(exist_ok=True, parents=True)
    if args.part in ("fit", "folds"):
        train(args.names, args.part == "folds")
    else:
        predict(args.names, args.part)
