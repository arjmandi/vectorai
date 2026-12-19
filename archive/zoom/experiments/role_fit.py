"""Train only on the common sampled population. No model selection."""

import time

import numpy as np
from catboost import CatBoostClassifier, Pool

from src.data import OUT
from src.edge_data import digest
from src.role_features import WRITERS, KEYS, LAYERS, combine
from src.vertex_data import titles
from src.vertex_study import verify

from .common import write
from .role_views import check, rows, samples_file

DEST = OUT / "roles"


def model_file(key):
    if key not in KEYS[1:]:
        raise ValueError("Check fitted method")
    return DEST / (key + ".cbm")


def restore():
    verify("ROLES-TREES.sha256", ("results/role_fit.csv",))
    inventory = rows("fit")
    if tuple(r["method"] for r in inventory) != KEYS[1:]:
        raise ValueError("Unexpected tree menu")
    result = {}
    for r in inventory:
        key = r["method"]
        f = model_file(key)
        if digest(f) != r["sha256"]:
            raise ValueError("Changed fit")
        net = CatBoostClassifier().load_model(str(f))
        if net.tree_count_ != 210 or len(net.feature_names_) != int(r["features"]):
            raise ValueError("Unrecognized model")
        result[key] = net
    return result


def examples():
    check("train")
    verify("ROLES-LEARN.sha256")
    verify("ROLES-SAMPLES.sha256", ("results/role_train.csv",))
    table = rows("train")
    if tuple(int(e["book"]) for e in table) != titles("train"):
        raise ValueError("Check titles")
    items = []
    for r in table:
        b = int(r["book"])
        f = samples_file(b)
        if digest(f) != r["sha256"]:
            raise ValueError("Training observations changed")
        with np.load(f, allow_pickle=False) as t:
            y = t["y"]
            if (
                len(y) != int(r["examples"])
                or int(y.sum()) != int(r["visible"])
                or np.any((y != 0) & (y != 1))
                or np.any(t["weight"] <= 0)
                or np.sum(t["weight"]) != float(r["mass"])
            ):
                raise ValueError("Changed sample exposures")
            np.testing.assert_array_equal(t["widths"], [1, 34, 70])
            if t["base"].shape != (len(y), 90) or any(t[k].shape != (len(y), 70) for k in WRITERS):
                raise ValueError("Missing or repeated feature block")
            items.append((t["base"], y, t["weight"]))
    return tuple(np.concatenate(s) for s in zip(*items, strict=True))


def fit(key, x, y, w):
    if (
        x.ndim != 2
        or len(x) != len(y)
        or len(w) != len(y)
        or x.dtype != np.float32
        or not np.isfinite(x).all()
        or not np.isfinite(w).all()
    ):
        raise ValueError("Invalid training panel")
    t = time.perf_counter()
    model = CatBoostClassifier(
        iterations=210,
        depth=6,
        learning_rate=0.10,
        l2_leaf_reg=2,
        thread_count=1,
        random_seed=724,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(Pool(x, label=y, weight=w, thread_count=1))
    elapsed = time.perf_counter() - t
    path = model_file(key)
    if path.exists():
        raise ValueError("Use a fresh destination")
    model.save_model(str(path))
    result = dict(
        method=key,
        rows=len(x),
        features=x.shape[1],
        positive=int(y.sum()),
        mass=float(w.sum()),
        seconds=elapsed,
        size=path.stat().st_size,
        sha256=digest(path),
    )
    print(key, len(x), x.shape[1], round(elapsed, 3), flush=True)
    return result


def main():
    x, y, w = examples()
    DEST.mkdir(exist_ok=True, parents=True)
    records = [fit("refit", x, y, w)]
    for writer in WRITERS:
        panels = []
        for b in titles("train"):
            with np.load(samples_file(b), allow_pickle=False) as t:
                panels.append(t[writer])
        extra = np.concatenate(panels)
        del panels
        if extra.shape != (len(y), 70):
            raise ValueError("Wrong rows")
        for size, k in zip((1, 34, 70), LAYERS, strict=True):
            z = combine(x, extra[:, :size])
            records.append(fit(writer + "_" + k, z, y, w))
            del z
        del extra
    if tuple(r["method"] for r in records) != KEYS[1:]:
        raise ValueError("Missing models")
    write("role_fit", records)


if __name__ == "__main__":
    main()
