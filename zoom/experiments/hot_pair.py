"""Structured evidence. A known two-title target permits an explicit pair state."""

import csv
import sys
import time

import numpy as np
from catboost import CatBoostClassifier

from src.data import CACHE, OUT, RESULTS

from .common import bootstrap, write


def train(model_name, source="fit", iterations=None):
    raw = np.load(CACHE / f"hot-{source}.npz")
    if model_name == "unary":
        x, y = raw["node"], raw["y"]
    elif model_name == "cover":
        x, y = raw["pair"], raw["label"]
    elif model_name == "links":
        x, y = np.column_stack([raw["pair"], raw["link"]]), raw["label"]
    else:
        raise ValueError(model_name)
    clf = CatBoostClassifier(
        iterations=iterations or (275 if model_name == "unary" else 340),
        depth=7,
        learning_rate=0.13,
        loss_function="Logloss",
        thread_count=3,
        random_seed=452,
        allow_writing_files=False,
        verbose=False,
    )
    t0 = time.perf_counter()
    clf.fit(x, y)
    clf.save_model(str(OUT / f"hot-{model_name}.cbm"))
    print(model_name, x.shape, round(time.perf_counter() - t0, 2), flush=True)


def padded(a, n, value=-1e6):
    out = np.full(
        (len(n), int(n.max()), *a.shape[1:]), value, dtype=np.result_type(a.dtype, np.float32)
    )
    out[np.arange(n.max())[None, :] < n[:, None]] = a
    return out


def predict(clf, x):
    return clf.predict(x, prediction_type="RawFormulaVal", thread_count=1)


def distribution(pairs, logits, n, temp=1.0):
    # The exact integral is exp(b+t*ell) normalized with a uniform initial state.
    # Subtracting the maximum makes ell nonpositive and leaves the trajectory unchanged.
    d = (logits - logits.max(axis=1, keepdims=True)) / temp
    mass = np.exp(d)
    mass /= mass.sum(1, keepdims=True)
    probability = np.zeros((len(n), int(n.max())), dtype="d")
    for j in [0, 1]:
        np.add.at(probability, (np.arange(len(n))[:, None], pairs[:, :, j]), mass)
    return probability, mass


def assess(split):
    f = np.load(CACHE / f"hot-{split}.npz")
    with (RESULTS / f"hot_{split}_ids.csv").open() as fd:
        records = list(csv.DictReader(fd))
    cats = np.array([r["category"] for r in records])
    n, m = f["n"], f["m"]
    pairs = padded(f["ij"], m, 0).astype(int)
    label = padded(f["y"], n, 0)
    assert np.all(label.sum(1) == 2)
    rows = np.arange(len(n))
    nodes = f["node"]
    pair = f["pair"]
    link = f["link"]
    tables = {}
    predictions = {}
    trace = {}

    def add(name, pred, conf):
        correct = np.take_along_axis(label, pred, axis=1)
        assert np.all(np.diff(np.sort(pred, axis=1), axis=1) > 0)
        predictions[name] = pred
        tables[name] = np.column_stack([correct.min(1), correct.mean(1)])
        trace[name] = conf

    def unary(name, a):
        mat = padded(a, n)
        rank = np.argsort(-mat, kind="stable", axis=1)
        y = np.take_along_axis(mat, rank, axis=1)
        add(name, rank[:, :2], y[:, 1] - y[:, 2])

    def joint(name, a):
        v = padded(a, m)
        rank = np.argsort(-v, kind="stable", axis=1)
        pred = pairs[rows, rank[:, 0]]
        gap = v[rows, rank[:, 0]] - v[rows, rank[:, 1]]
        add(name, pred, gap)
        return v

    def model(k):
        return CatBoostClassifier().load_model(str(OUT / f"hot-{k}.cbm"))

    unary("bm25", nodes[:, 0])
    unary("unary", predict(model("unary"), nodes))
    cover = joint("coverage", predict(model("cover"), pair))
    net = model("links")
    z = joint("links", predict(net, np.column_stack([pair, link])))
    corrupted = link.copy()
    rng = np.random.default_rng(952)
    offset = 0
    for cnt in m:
        corrupted[offset : offset + cnt] = rng.permutation(corrupted[offset : offset + cnt])
        offset += cnt
    joint("shuffled", predict(net, np.column_stack([pair, corrupted])))
    scores, prob = distribution(pairs, z, n)
    rank = np.argsort(-scores, axis=1, kind="stable")
    add("marginal", rank[:, :2], scores[rows, rank[:, 1]] - scores[rows, rank[:, 2]])
    assert np.all((prob.argmax(1) == z.argmax(1)))
    np.savez_compressed(
        RESULTS / f"hot_{split}_predictions.npz",
        n=n,
        y=label,
        pairs=pairs,
        logits=z,
        plain=cover,
        **{k: v for k, v in predictions.items()},
    )
    results = []
    ci = []
    for group, use in [
        ("all", n >= 2),
        ("ten", n == 10),
        ("bridge", cats == "bridge"),
        ("comparison", cats == "comparison"),
    ]:
        for tag, v in tables.items():
            results.append(
                dict(
                    group=group,
                    method=tag,
                    n=use.sum(),
                    pair_em=v[use, 0].mean(),
                    recall=v[use, 1].mean(),
                    covered=int(v[use, 0].sum()),
                )
            )
            if group == "all":
                print(
                    split, tag, round(v[use, 0].mean(), 5), round(v[use, 1].mean(), 5), flush=True
                )
            if tag == "links":
                continue
            for j, metric in enumerate(["pair_em", "recall"]):
                # Bootstrap paired questions. This is a question-pool measure.
                delta = tables["links"][use, j] - v[use, j]
                d, lower_ci, u = bootstrap(delta, np.arange(len(delta)), n=2500)
                ci.append(dict(group=group, control=tag, metric=metric, delta=d, lo=lower_ci, hi=u))
    write(f"hot_{split}", results)
    write(f"hot_{split}_ci", ci)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        if s in ["unary", "cover", "links"]:
            train(s)
        else:
            assess(s)
