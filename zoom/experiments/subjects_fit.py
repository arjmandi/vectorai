"""Training-only first-keyword and whole-support labels for a common sample."""

import csv
import re
import time

import numpy as np
from catboost import CatBoostClassifier, Pool

from src.data import OUT, RESULTS
from src.edge_data import digest
from src.role_grade import PRIMARY
from src.subjects import CHOICES, SEED, Vocabulary, draw, matches, norm
from src.vertex_data import titles
from src.vertex_study import verify

from .common import write
from .hop_data import FILES, HOME, chapter, labels
from .subjects_prior import priorfile
from .volume_data import full

DEST = OUT / "subjects"


def rows(name):
    with (RESULTS / f"subjects_{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def keys(split):
    """Permitted here for train only. Diagnostic readers must check a decision seal first."""
    import pyarrow.parquet as pq

    if split != "train":
        raise ValueError("Only training terms may enter a fit")
    eligible = {t for b in titles(split) for t in full(b)["questions"]}
    result = {}
    for name in sorted(FILES):
        if not name.endswith(".parquet"):
            continue
        path = HOME / name
        if digest(path) != FILES[name]["sha256"]:
            raise ValueError("Changed source")
        tab = pq.read_table(path, columns=["question", "keywords"])
        for t in tab.to_pylist():
            q = t["question"]
            if q in eligible:
                if q in result:
                    raise ValueError("Duplicate training question")
                result[q] = parse(t["keywords"])
    if set(result) != eligible:
        raise ValueError("Incomplete labels")
    return result


def parse(text):
    return norm(re.sub(r"^\s*\d+\s*:\s*", "", text.splitlines()[0]))


def source(r):
    b = int(r["book"])
    p = priorfile(b)
    if digest(p) != r["sha256"] or int(r["fold"]) != b % 4:
        raise ValueError("Check omitted group")
    with np.load(p, allow_pickle=False) as t:
        return {k: t[k] for k in ("ids", "words", PRIMARY)}


def sample(b, data, keyword):
    if b not in titles("train"):
        raise ValueError("Training only")
    t = time.perf_counter()
    x = full(b)
    orig = chapter(b)
    marked = labels(b)
    if x["questions"] != orig["questions"]:
        raise ValueError("Question alignment changed")
    voc = Vocabulary.write(x["docs"])
    width = len(voc.terms)
    ref = [keyword[q] for q in x["questions"]]
    y = np.asarray(ref)[:, None] == np.asarray(voc.terms)[None, :]
    words, _ = matches(orig["docs"], voc.terms)
    shared = np.vstack([words[:, k].all(1) for k in marked["target"]])
    ground = [
        all(key in norm(orig["docs"][j]) for j in indices)
        for key, indices in zip(ref, marked["target"], strict=True)
    ]
    i, j, weight = draw(y, shared, SEED + b)
    training = []
    for row, (q, idx, s) in enumerate(zip(x["questions"], data["ids"], data[PRIMARY], strict=True)):
        a, head = voc.inputs(q, idx, s)
        training.append(a[j[i == row]])
    table = np.vstack(training)
    if table.shape[0] != len(i) or table.dtype != np.float32 or not np.isfinite(table).all():
        raise ValueError("Invalid training panel")
    four = np.asarray(marked["hops"]) == 4
    stats = dict(
        book=b,
        terms=width,
        questions=len(ref),
        available=y.sum(),
        shared=shared.sum(),
        bodies=len(x["docs"]),
        all_literal=sum(ground),
        four=int(four.sum()),
        four_literal=int((four & ground).sum()),
        rows=len(table),
        columns=table.shape[1],
        names=head,
        seconds=time.perf_counter() - t,
    )
    return (table, y[i, j], shared[i, j], weight), stats


def model_file(name):
    if name not in CHOICES:
        raise ValueError("Check subject predictor")
    return DEST / (name + ".cbm")


def predict(model, x):
    return model.predict(x, prediction_type="RawFormulaVal", thread_count=1)


def fit(name, x, names, label, mass):
    features = np.ascontiguousarray(x[:, :names]) if name == "names" else x
    model = CatBoostClassifier(
        iterations=192,
        depth=6,
        learning_rate=0.1,
        l2_leaf_reg=3,
        thread_count=2,
        random_seed=SEED,
        border_count=64,
        loss_function="Logloss",
        allow_writing_files=False,
        verbose=False,
    )
    t = time.perf_counter()
    model.fit(Pool(features, label=label.astype("i"), weight=mass, thread_count=2))
    stop = time.perf_counter()
    dst = model_file(name)
    model.save_model(str(dst))
    other = CatBoostClassifier().load_model(str(dst))
    np.testing.assert_array_equal(predict(other, features[::97]), predict(model, features[::97]))
    return dict(
        model=name,
        width=features.shape[1],
        rows=len(label),
        positive=label.sum(),
        weight=mass.sum(),
        seconds=stop - t,
        sha256=digest(dst),
    )


def restore():
    verify("SUBJECTS-MODELS.sha256")
    models = {}
    for r in rows("models"):
        name = r["model"]
        path = model_file(name)
        if digest(path) != r["sha256"]:
            raise ValueError("Changed model")
        model = CatBoostClassifier().load_model(str(path))
        if len(model.feature_names_) != int(r["width"]) or model.tree_count_ != 192:
            raise ValueError("Check parameters")
        models[name] = model
    if tuple(models) != CHOICES:
        raise ValueError("Incomplete model set")
    return models


def main():
    for item in (
        "SUBJECTS",
        "SUBJECTS-PRIOR",
        "SUBJECTS-INPUTS",
        "SUBJECTS-FIT",
        "SUBJECTS-SAMPLE",
        "SUBJECTS-LEARN",
    ):
        verify(item + ".sha256")
    DEST.mkdir(exist_ok=True)
    truth = keys("train")
    observations = []
    measurements = []
    for r in rows("inputs"):
        b = int(r["book"])
        panel, info = sample(b, source(r), truth)
        observations.append(panel)
        measurements.append(info)
        print(b, info["available"], info["questions"], round(info["seconds"], 2), flush=True)
    if tuple(r["book"] for r in measurements) != titles("train"):
        raise ValueError("Wrong training books")
    write("subjects_training", measurements)
    x, y, v, w = (np.concatenate(k) for k in zip(*observations, strict=True))
    models = []
    for key in CHOICES:
        record = fit(key, x, measurements[0]["names"], v if key == "shared" else y, w)
        print(key, record["width"], round(record["seconds"], 2), flush=True)
        models.append(record)
    write("subjects_models", models)


if __name__ == "__main__":
    main()
