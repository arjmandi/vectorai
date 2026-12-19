"""Train compact lexical and directional reordering on common examples."""

import csv
import time

import numpy as np
from catboost import CatBoostClassifier, Pool

from src.data import OUT, RESULTS
from src.edge_data import digest
from src.rapid import ENCODERS, LAYERS, LEX, NOMINAL, price
from src.vertex_data import titles
from src.vertex_study import verify

from .common import write
from .rapid_training import check, file

DIR = OUT / "rapid"
OPTIONS = (("lex", "lex"), *((k, f) for k in ENCODERS for f in LAYERS))


def path(mode, layer):
    if (mode, layer) not in OPTIONS:
        raise ValueError("Check model key")
    return DIR / f"{mode}-{layer}.cbm"


def rows(name):
    with (RESULTS / ("rapid_" + name + ".csv")).open(newline="") as stream:
        return list(csv.DictReader(stream))


def load():
    verify("RAPID-TREES.sha256")
    bundle = {}
    for row, option in zip(rows("fits"), OPTIONS, strict=True):
        m, f = option
        target = path(m, f)
        if (
            row["mode"] != m
            or row["layer"] != f
            or digest(target) != row["sha256"]
            or int(row["features"]) != LEX + LAYERS.get(f, 0)
        ):
            raise ValueError("Model metadata differs")
        model = CatBoostClassifier().load_model(str(target))
        if model.tree_count_ != 210 or len(model.feature_names_) != int(row["features"]):
            raise ValueError("Unexpected model")
        bundle[option] = model
    return bundle


def features():
    verify("RAPID-SAMPLES.sha256")
    for b, row in zip(titles("train"), rows("samples"), strict=True):
        if int(row["book"]) != b or digest(file(b)) != row["sha256"]:
            raise ValueError("Changed estimation cases")
        with np.load(file(b), allow_pickle=False) as t:
            y = t["y"]
            if (
                y.shape != (int(row["eligible"]), NOMINAL)
                or y.dtype != bool
                or y.sum() != int(row["hits"])
            ):
                raise ValueError("Incorrect training labels")
            yield t


def fit():
    check("train")
    verify("RAPID-FIT.sha256")
    DIR.mkdir(exist_ok=True, parents=True)
    stats = []
    x, y = [np.concatenate(a) for a in zip(*((r["lex"], r["y"]) for r in features()), strict=True)]
    x = x.reshape(-1, LEX)
    y = y.reshape(-1).astype("i")
    prev, extra = None, None
    for m, f in OPTIONS:
        if m != "lex" and m != prev:
            extra = np.concatenate([r[m] for r in features()]).reshape(-1, LAYERS["relative"])
            prev = m
        values = price(x, f, extra)
        if not np.isfinite(values).all() or len(values) != len(y):
            raise ValueError("Missing or repeated training features")
        start = time.perf_counter()
        tree = CatBoostClassifier(
            iterations=210,
            depth=6,
            learning_rate=0.1,
            l2_leaf_reg=2,
            random_seed=724,
            thread_count=1,
            border_count=64,
            verbose=False,
            allow_writing_files=False,
        ).fit(Pool(values, label=y, thread_count=1))
        elapsed = time.perf_counter() - start
        dest = path(m, f)
        if dest.exists():
            raise ValueError("Use an empty target directory")
        tree.save_model(str(dest))
        t = dict(
            mode=m,
            layer=f,
            count=len(y),
            hits=int(y.sum()),
            features=values.shape[1],
            cost=elapsed,
            size=dest.stat().st_size,
            sha256=digest(dest),
        )
        print(m, f, t["count"], t["hits"], t["features"], round(elapsed, 2), flush=True)
        stats.append(t)
    write("rapid_fits", stats)


if __name__ == "__main__":
    fit()
