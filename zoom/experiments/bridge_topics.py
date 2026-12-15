"""Learn shared-word hypotheses by book, separate from the passage relevance predictor."""

import sys
import time

import numpy as np
from catboost import CatBoostClassifier

from src.connections import Dictionary
from src.novel_hops import standard

from .common import write
from .hop_data import HOME, chapter, labels, titles
from .hop_features import signals
from .hop_fit import fit


def arrays(j, task="hop"):
    if task == "hop":
        return chapter(j), signals(j)
    from .volume_data import full
    from .volume_features import scores

    return full(j), scores(j)


def root(task):
    return HOME if task == "hop" else HOME / "volumes"


def topic_inputs(j, mode, task="hop"):
    book, s = arrays(j, task)
    lex = standard(s["tfidf"]) + standard(s["bm"]) + standard(s["characters"])
    if mode == "mixed":
        main = s["mixed"]
        other = [s["late"], s["dense"], s["tfidf"]]
    elif mode == "lex":
        main = lex
        other = [s["characters"], s["bm"], s["tfidf"]]
    elif mode == "dense":
        main = lex + 2 * standard(s["dense"])
        other = [s["dense"], s["bm"], s["tfidf"]]
    else:
        raise ValueError(mode)
    order = np.argsort(-main, axis=1, kind="stable")[:, :32]
    d = Dictionary.build(book["docs"])
    terms = []
    for i, query in enumerate(book["questions"]):
        keys, a = d.inputs(query, order[i], [x[i] for x in [main, *other]])
        terms.append((keys, a))
    return d, terms


def build(j, mode, task):
    assert j in titles("train")
    d, terms = topic_inputs(j, mode, task)
    rng = np.random.default_rng(1289 + j)
    if task == "hop":
        gold = labels(j)["target"]
    else:
        from .volume_data import gold as reference

        q = reference(j)
        gold = [
            [q["aligned"][k][0] for k in row] if all(q["aligned"][k] for k in row) else []
            for row in q["target"]
        ]
    x, y = [], []
    for z, (ids, a) in zip(gold, terms, strict=True):
        if not len(z) or not len(ids):
            continue
        if len(set(z)) > 1:
            hits = np.asarray((d.count[z][:, ids] > 0).sum(0)).ravel()
            target = hits == len(z)
        else:
            target = np.zeros(len(ids), bool)
        kept = (rng.random(len(ids)) < 0.12) | target
        x.append(a[kept])
        y.append(target[kept])
    return np.vstack(x), np.concatenate(y).astype("i1")


def fit_models(mode, task):
    train = titles("train")
    data = {}
    rows = []
    t = time.perf_counter()
    for j in train:
        a, y = build(j, mode, task)
        data[j] = (a, y)
        rows.append(dict(book=j, n=len(y), positive=int(y.sum()), features=a.shape[1]))
        print(
            "examples", mode, j, len(y), int(y.sum()), round(time.perf_counter() - t, 1), flush=True
        )
    write(f"{task}_topics_{mode}_training", rows)
    for skip in (-1, 0, 1, 2, 3):
        part = [j for j in train if j % 4 != skip]
        x = np.vstack([data[j][0] for j in part])
        y = np.concatenate([data[j][1] for j in part])
        model = fit(x, y, iters=160, seed=6460)
        model.save_model(str(root(task) / f"topic-{mode}-{skip}.cbm"))
        print(
            "fit", mode, skip, len(y), int(y.sum()), round(time.perf_counter() - t, 1), flush=True
        )


def apply(j, mode, task):
    skip = j % 4 if j in titles("train") else -1
    model = CatBoostClassifier().load_model(str(root(task) / f"topic-{mode}-{skip}.cbm"))
    d, terms = topic_inputs(j, mode, task)
    size = [len(keys) for keys, a in terms]
    block = np.vstack([a for keys, a in terms if len(keys)])
    raw = model.predict(block, prediction_type="RawFormulaVal", thread_count=2)
    offsets = np.r_[0, np.cumsum(size)]
    records = []
    selected = []
    weights = []
    for i, (items, a) in enumerate(terms):
        rec, chosen, p = d.assign(items, raw[offsets[i] : offsets[i + 1]], a)
        if len(chosen) < 32:
            raise ValueError("Too few topic words for this book")
        selected.append(chosen)
        weights.append(p)
        records.append(rec)
    dest = root(task) / f"topic-{mode}-{j}.npz"
    features = np.asarray(records, dtype="f")
    if task == "volume":
        features = features.astype("f2")
    tmp = dest.with_suffix(".temporary.npz")
    np.savez_compressed(tmp, keys=selected, weights=weights, features=features)
    tmp.replace(dest)
    return dict(
        book=j,
        questions=len(size),
        mean_topics=float(np.mean(size)),
        passages=d.count.shape[0],
        stored=dest.stat().st_size,
    )


def run(mode, task):
    t = time.perf_counter()
    rows = []
    for j in titles("all"):
        s = time.perf_counter()
        stats = apply(j, mode, task)
        rows.append(dict(**stats, seconds=time.perf_counter() - s))
        print(
            "apply",
            mode,
            j,
            round(stats["mean_topics"], 1),
            round(time.perf_counter() - t, 1),
            flush=True,
        )
        write(f"{task}_topics_{mode}", rows)


if __name__ == "__main__":
    task = sys.argv[1]
    assert task in ("hop", "volume")
    for mode in sys.argv[2:]:
        fit_models(mode, task)
        run(mode, task)
