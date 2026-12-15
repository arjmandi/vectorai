"""Per-document classification and span selection with fixed TF-IDF features."""

import csv
import gzip
import json
import sys
import time

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC

from src.clause_data import CACHE, RESULTS, read


def vectorizers():
    return [
        TfidfVectorizer(
            ngram_range=(1, 2), min_df=3, max_features=90000, sublinear_tf=True, dtype=np.float32
        ),
        TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=4,
            max_features=70000,
            sublinear_tf=True,
            dtype=np.float32,
        ),
    ]


def combine(maps):
    return normalize(sparse.hstack(maps, format="csr"), copy=False)


def fit_models(texts, x, y, mode):
    shape = (x.shape[1] + 1, y.shape[1], 3 if mode == "class" else 1)
    w = np.zeros(shape, dtype=np.float32)
    for k in range(y.shape[1]):
        model = LinearSVC(
            dual=False,
            C=1.0,
            max_iter=1500,
            random_state=313,
            class_weight=("balanced" if mode == "span" else None),
        )
        model.fit(x, y[:, k].astype(int))
        if model.n_iter_ >= model.max_iter:
            raise RuntimeError("Preliminary SVM did not converge")
        if mode == "class" and len(model.classes_) == 2:
            w[-1, k] = -30
            for sign, j in zip([-1, 1], model.classes_, strict=True):
                w[:-1, k, j] = model.coef_[0] * sign
                w[-1, k, j] = model.intercept_[0] * sign
        else:
            w[:-1, k] = model.coef_.T
            w[-1, k] = model.intercept_
        if k % 4 == 0:
            print(mode, k, x.shape, x.nnz, len(texts), flush=True)
    return w


def fit():
    train = read("train")
    answers = train.marks()
    start = time.perf_counter()
    maps = vectorizers()
    x = combine([v.fit_transform(train.spans) for v in maps])
    t1 = time.perf_counter()
    a = fit_models(train.spans, x, answers.marked, "span")
    del x
    t2 = time.perf_counter()
    dx = combine([v.transform(train.text) for v in maps])
    b = fit_models(train.text, dx, answers.tag, "class")
    with gzip.open(CACHE / "lexical.json.gz", "wt") as f:
        json.dump([{s: int(i) for s, i in v.vocabulary_.items()} for v in maps], f, sort_keys=True)
    np.savez(CACHE / "lexical.npz", a=a, b=b, word=maps[0].idf_, char=maps[1].idf_)
    return t1 - start, t2 - t1, time.perf_counter() - t2


def predict(book):
    start = time.perf_counter()
    maps = vectorizers()
    with gzip.open(CACHE / "lexical.json.gz", "rt") as f:
        vocabulary = json.load(f)
    with np.load(CACHE / "lexical.npz") as saved:
        a, b = saved["a"], saved["b"]
        for v, z, w in zip(maps, vocabulary, ["word", "char"], strict=True):
            v.vocabulary = z
            v.idf_ = saved[w]
    ready = time.perf_counter()
    items = [v.transform(book.spans) for v in maps]
    cosine = (items[0] @ maps[0].transform(book.claims).T).toarray()
    score = combine(items) @ a[:-1, :, 0] + a[-1, :, 0]
    dx = combine([v.transform(book.text) for v in maps])
    tag = (dx @ b[:-1].reshape(dx.shape[1], -1)).reshape(len(book), 17, 3) + b[-1]
    finished = time.perf_counter()
    np.savez(CACHE / f"lexical-{book.name}.npz", score=score, tag=tag, cosine=cosine)
    return ready - start, finished - ready


def run(stage):
    if stage not in ("dev", "test"):
        raise ValueError("use dev or test")
    book = read(stage)
    work = fit() if stage == "dev" else (0, 0, 0)
    opening, paid = predict(book)
    report = dict(
        split=stage,
        documents=len(book),
        spans=book.ptr[-1],
        dictionary_s=work[0],
        span_train_s=work[1],
        class_train_s=work[2],
        setup_s=opening,
        paid_s=paid,
        bytes=sum((CACHE / x).stat().st_size for x in ["lexical.json.gz", "lexical.npz"]),
    )
    with open(RESULTS / f"clause_lexical_{stage}.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=report)
        w.writeheader()
        w.writerow(report)
    print(report, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
