"""Fit observable source and repair probabilities on tuning data only."""

import gc
import json
from hashlib import sha256
from time import perf_counter

import numpy as np
from catboost import CatBoost

from src.beacon import locate, require
from src.chime_fit import paid_features, positions
from src.nearby import KINDS, VIEWS, design, selected
from src.nearby_model import HOME, TARGETS, Models, identity, prob
from src.velocity_store import check_seals

from .common import write
from .nearby_data import file_digest, narrow, training


def select(d, view):
    n = len(d.source)
    extra = d.streams.features(d.y, view) if view in KINDS else None
    local, request = design(d.y, extra)
    use = d.source[np.arange(n), locate(d.y)]
    yield "source", local, d.source.ravel()
    yield "shortfall", request[use], d.shortfall[use]
    rows = d.paid_rows
    usable = use[rows]
    yield "repair", request[rows][usable], d.gain[usable]
    x = paid_features(
        selected(d.y, rows),
        local.reshape(n, 8, -1)[rows].reshape(len(rows) * 8, -1),
        *positions(selected(d.y, rows)),
        d.paid.reshape(-1, 7),
    )
    yield "paid", x, d.source[rows].ravel()


def fit(x, z, target, file, rounds=192):
    require(
        x.ndim == 2
        and z.shape == (len(x),)
        and 0 <= z.min() < z.max() <= 1
        and np.isfinite(x).all()
        and 0 < rounds <= 192,
        "Bad fitting data",
    )
    learner = CatBoost(
        dict(
            iterations=rounds,
            depth=5,
            learning_rate=0.08,
            l2_leaf_reg=4,
            border_count=64,
            loss_function="CrossEntropy",
            thread_count=1,
            random_seed=496271 + TARGETS.index(target),
            verbose=False,
            allow_writing_files=False,
        )
    )
    t = perf_counter()
    learner.fit(x, z.astype(float))
    elapsed = perf_counter() - t
    learner.save_model(str(file))
    again = CatBoost().load_model(str(file))
    require(
        np.array_equal(prob(learner, x), prob(again, x)) and again.tree_count_ == rounds,
        "Prediction changed after reload",
    )
    return dict(seconds=elapsed, trees=rounds, bytes=file.stat().st_size, sha=file_digest(file))


def main():
    check_seals("NEARBY-PLAN", "NEARBY-FIT-CODE", "BEACON-FIT-CODE", "CHIME-FIT-CODE")
    d = training()
    HOME.mkdir(exist_ok=True, parents=True)
    records = []
    data = {}
    hashes = {}
    for view in VIEWS:
        train = narrow(d) if view == "small" else d
        for target, x, z in select(train, view):
            key = identity(view, target)
            h = sha256()
            for a in (x, z):
                h.update(np.ascontiguousarray(a))
            if key in data:
                require(data[key] == h.hexdigest(), "Shared training rows changed")
                continue
            data[key] = h.hexdigest()
            info = fit(x, z, target, HOME / (key + ".cbm"))
            hashes[key] = info["sha"]
            row = dict(
                view=view,
                target=target,
                rows=len(x),
                features=x.shape[1],
                mean=z.mean(),
                **info,
                training=h.hexdigest(),
                source=d.digest,
            )
            records.append(row)
            print(
                key, len(x), x.shape[1], round(z.mean(), 5), round(info["seconds"], 3), flush=True
            )
        del x, z
        gc.collect()
    dest = HOME / "models.json"
    dest.write_text(json.dumps(dict(hashes=hashes, inputs=data), sort_keys=True, indent=2) + "\n")
    for v in VIEWS:
        Models(v)
    write("nearby_fit", [dict(**r, inventory=file_digest(dest)) for r in records])
    print("verified", len(records), "models", sum(r["bytes"] for r in records), "bytes")


if __name__ == "__main__":
    main()
