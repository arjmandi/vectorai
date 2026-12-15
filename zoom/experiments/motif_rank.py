"""Fit and serve matched policies on the existing fragment candidates."""

import sys
import time

import numpy as np
from catboost import CatBoostClassifier

from src.fragment_rank import sample
from src.motif_rank import GOALS, SCOPES, labels, representation, simple

from .common import write
from .motif_data import HOME, SAVE, fit_data, location
from .motif_fit import prediction
from .motif_walk import jumps
from .volume_data import titles


def trained(mode, goal):
    return SAVE / f"{mode}_{goal}.cbm"


def scores(j):
    return HOME / f"output-{j}.npz"


def observe(j):
    with np.load(location(j)) as v, np.load(prediction(j)) as s:
        prior = v["logits"]
        words = v["words"]
        m = np.unpackbits(v["match"], axis=-1).astype("f")
        df = v["features"][:, :, 0]
        if (df <= 0).any():
            raise ValueError("Empty word")
        return prior, words, m, df, dict(s), np.load(jumps(j), mmap_mode="r")


def sample_rows(j, mode):
    if j not in titles("train"):
        raise ValueError("Fitting rows from training only")
    v = observe(j)
    with np.load(fit_data(j)) as b:
        loc = b["loc"]
        h = b["hit"]
        k = b["k"]
    p = v[0][loc]
    targets = labels(h, k, p)
    rank = np.argsort(-p, axis=1, kind="stable")
    u, d, weights = sample(np.take_along_axis(h, rank, axis=1), 16008 + j, head=64, tail=48)
    c = rank[u, d]
    features = representation(*v, mode)
    block = features[loc[u], c]
    out = dict(x=block, weight=weights.astype("f"))
    for name, (y, w) in targets.items():
        out[name] = y[u, c]
        out[name + "_weight"] = w[u]
    return out


def fit(mode):
    start = time.perf_counter()
    a = [sample_rows(j, mode) for j in titles("train")]
    data = {t: np.concatenate([v[t] for v in a]) for t in a[0]}
    del a
    build = time.perf_counter() - start
    x = data["x"]
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite features")
    for g, goal in enumerate(GOALS):
        t = time.perf_counter()
        y = data[goal]
        w = data["weight"] * data[goal + "_weight"]
        w = w / w.mean()
        model = CatBoostClassifier(
            iterations=180,
            learning_rate=0.085,
            depth=6,
            random_seed=49005,
            verbose=False,
            allow_writing_files=False,
            border_count=96,
            l2_leaf_reg=6.0,
            loss_function="CrossEntropy",
            thread_count=2,
        )
        model.fit(x, y, sample_weight=w)
        a = time.perf_counter()
        p = trained(mode, goal)
        model.save_model(str(p))
        print(mode, goal, len(y), x.shape[1], round(a - t, 2), flush=True)
        yield dict(
            mode=mode,
            goal=goal,
            n=len(y),
            features=x.shape[1],
            payoff=y.sum(dtype="d"),
            design=build if not g else 0.0,
            fit=a - t,
            save=time.perf_counter() - a,
            bytes=p.stat().st_size,
        )


def readers():
    return {
        (mode, goal): CatBoostClassifier().load_model(str(trained(mode, goal)))
        for mode in SCOPES
        for goal in GOALS
    }


def predict(book, models, part):
    if book in titles("train") or book not in titles(part):
        raise ValueError("Invalid book")
    start = time.perf_counter()
    v = observe(book)
    z, w, match, df, f, _ = v
    outputs = dict(prior=z, **dict(simple(z, match, df, f)))
    init = time.perf_counter() - start
    for mode in SCOPES:
        t = time.perf_counter()
        x = representation(*v, mode)
        ready = time.perf_counter()
        for goal in GOALS:
            model = models[mode, goal]
            score = model.predict(
                x.reshape(-1, x.shape[-1]), prediction_type="RawFormulaVal", thread_count=1
            )
            outputs[mode + "_" + goal] = score.reshape(z.shape).astype("f")
        yield dict(
            book=book,
            mode=mode,
            n=len(z),
            width=z.shape[1],
            load=init if mode == SCOPES[0] else 0.0,
            features=ready - t,
            combined=time.perf_counter() - ready,
        )
    if not all(t.shape == z.shape and np.isfinite(t).all() for t in outputs.values()):
        raise ArithmeticError("Invalid reply scores")
    np.savez(scores(book), **outputs)


def run(job):
    records = []
    if job == "train":
        for mode in SCOPES:
            records.extend(fit(mode))
            write("motif_rank_fit", records)
    else:
        models = readers()
        for j in titles(job):
            records.extend(predict(j, models, job))
            write("motif_rank_" + job, records)
            print("output", j, flush=True)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        run(job)
