"""Train article-comparison models on the additional calibration papers only."""

import argparse
import gc
import json
import time

import numpy as np
from catboost import CatBoostRanker, CatBoostRegressor

from src.data import OUT

from .common import write
from .edit_build import labeled
from .edit_data import FIT

NODES = ("absolute", "relative", "center", "ranking")
EDGES = ("difference", "change")
ALL = (*NODES, *EDGES)
SEED = 191207


def filename(head, j, extension="cbm"):
    return OUT / f"edit-{head}-{j}.{extension}"


def data(rows, head, j):
    rng = np.random.default_rng(SEED + 11 * j)
    n = sum((len(r.states[j].overlap) if head in EDGES else r.paths.size[j]) for r, _ in rows)
    d = {"difference": 234, "change": 457}.get(head, 234)
    feature = np.empty((n, d), "f")
    target = np.empty(n, "f")
    index = np.empty(n, "i")
    start = 0
    for i, (r, truth) in enumerate(rows):
        if r.part not in FIT:
            raise ValueError("Wrong training paper")
        z = r.states[j]
        y = truth[j]
        if head in EDGES:
            graph = z.graph()
            delta = graph.changes(y)
            swap = rng.random(graph.m) < 0.5
            values = z.inputs(head)
            values[swap] = z.inputs(head, True, swap)
            delta[swap] *= -1
            y = delta
        else:
            values = z.x
            if head == "center":
                values = values - values.mean(0)
            if head in ("center", "relative"):
                y = y - y.mean()
        here = slice(start, start + len(y))
        feature[here] = values
        target[here] = y
        index[here] = i
        start += len(y)
    if start != n or not np.isfinite(target).all() or not np.isfinite(feature).all():
        raise ValueError("Incomplete matrix")
    return feature, target, index


def fit(rows, head, j, threads, smoke=False):
    a = time.perf_counter()
    x, y, index = data(rows, head, j)
    b = time.perf_counter()
    options = dict(
        iterations=10 if smoke else 380,
        depth=6,
        learning_rate=0.06,
        random_seed=SEED + j,
        l2_leaf_reg=6.0,
        rsm=0.85,
        thread_count=threads,
        verbose=False,
        allow_writing_files=False,
    )
    if head == "ranking":
        model = CatBoostRanker(loss_function="PairLogit:max_pairs=128", **options)
        model.fit(x, y, group_id=index)
    else:
        model = CatBoostRegressor(loss_function="RMSE", **options)
        model.fit(x, y)
    c = time.perf_counter()
    pred = model.predict(x, thread_count=threads)
    scale = 1.0
    if head == "ranking":
        # A ranker's score has no natural units. Convert training differences
        # to a common scale using only within-article contrasts.
        size = np.maximum(1, np.bincount(index))

        def off(v):
            return v - (np.bincount(index, v) / size)[index]

        f = off(pred)
        h = off(y)
        scale = float(max(0.0, f @ h / max(1.0e-14, f @ f)))
    report = dict(
        head=head,
        level=j,
        papers=len(rows),
        n=len(y),
        features=x.shape[1],
        scale=scale,
        prepare=b - a,
        fit=c - b,
        steps=model.tree_count_,
        threads=threads,
    )
    if not smoke:
        model.save_model(str(filename(head, j)))
        filename(head, j, "json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)
    return report


def run(models, threads, smoke=False):
    rows = list(labeled(FIT))
    if len(rows) != 1263:
        raise ValueError("Missing or repeated training sample")
    for head in models:
        records = []
        for j in range(3):
            records.append(fit(rows[:24] if smoke else rows, head, j, threads, smoke))
            gc.collect()
        if not smoke:
            write("edit_fit_" + head, records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+", choices=ALL)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    run(args.models, args.threads, args.smoke)
