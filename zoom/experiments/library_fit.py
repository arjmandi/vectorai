"""Build compressed lexical operators and train local classifiers only on training titles."""

import argparse
import time

import numpy as np
from catboost import CatBoostClassifier, Pool

from src.fragment_rank import marks, sample
from src.library_search import METHODS, MiniBook

from .common import write
from .dictionary_parity import load
from .library_route import HOME, SAVE
from .volume_data import BASE, full, gold, titles


def path(j):
    return HOME / f"book-{j}.npz"


def compile_group(part):
    sse = load("sse")
    rows = []
    for j in titles(part):
        x = full(j)
        start = time.perf_counter()
        book = MiniBook.build(x["docs"], {})
        lexical = time.perf_counter()
        book.bank["sse"] = sse.encode(x["docs"])
        static = time.perf_counter()
        with np.load(BASE / f"bge-{j}.npz") as a:
            book.bank["bge"] = a["d"]
            paid = float(a["write"])
        dense = time.perf_counter()
        book.save(path(j))
        saved = time.perf_counter()
        reopened = MiniBook.load(path(j), "dense")
        stop = time.perf_counter()
        assert reopened.vocab == book.vocab
        assert np.array_equal(reopened.words, book.words)
        total = path(j).stat().st_size
        s = book.bank["sse"].nbytes
        d = book.bank["bge"].nbytes
        rows.append(
            dict(
                j=j,
                n=len(book.words),
                bytes=total,
                term_bytes=total - s - d,
                sse_bytes=s,
                bge_bytes=d,
                lex=lexical - start,
                sse=static - lexical,
                bge_load=dense - static,
                bge_write=paid,
                save=saved - dense,
                load=stop - saved,
            )
        )
        print(j, len(book.words), total, round(stop - start, 3), flush=True)
    write(f"library_fit_books_{part}", rows)


def example(j, method, table):
    x = full(j)
    qs = x["questions"]
    m = MiniBook.load(path(j), method)
    q = {}
    if method in ("static", "dense"):
        q["sse"] = table.encode(qs, True)
    if method == "dense":
        with np.load(BASE / f"bge-{j}.npz") as a:
            q.update(bge=a["q"], raw=a["raw"])
    z = m.lookup(qs, q, method)
    keep, hit, need = marks(gold(j), z.ids)
    u, v, w = sample(hit, seed=7231 + 17 * j)
    return z.fields[keep[u], v], hit[u, v], w, z.names, len(keep), (hit.sum(1) == need).mean()


def dest(method, context=True):
    return SAVE / (method + ("" if context else "_flat") + ".cbm")


def fit():
    start = time.perf_counter()
    table = load("sse")
    rows = []
    for method in METHODS:
        examples = [example(j, method, table) for j in titles("train")]
        x, y, w = [np.concatenate([a[k] for a in examples]) for k in range(3)]
        names = examples[0][3]
        assert all(v[3] == names for v in examples)
        context = np.array([k.startswith(("mix_", "terms_")) for k in names])
        print(method, x.shape, y.sum(), time.perf_counter() - start, flush=True)
        for enabled in (False, True):
            subset = x if enabled else x[:, ~context]
            s = time.perf_counter()
            pool = Pool(subset, label=y.astype("i"), weight=w)
            model = CatBoostClassifier(
                iterations=210,
                depth=6,
                learning_rate=0.10,
                l2_leaf_reg=2,
                thread_count=2,
                random_seed=724,
                allow_writing_files=False,
                verbose=False,
            )
            model.fit(pool)
            model.save_model(str(dest(method, enabled)))
            sample_size = sum(a[4] for a in examples)
            coverage = sum(a[4] * a[5] for a in examples) / sample_size
            rows.append(
                dict(
                    method=method,
                    context=enabled,
                    features=subset.shape[1],
                    train=sample_size,
                    complete=coverage,
                    sample=len(y),
                    positive=y.sum(),
                    mass=w.sum(),
                    seconds=time.perf_counter() - s,
                    bytes=dest(method, enabled).stat().st_size,
                )
            )
            print(rows[-1], flush=True)
    write("library_fit", rows)


def reader(method, context=True):
    return CatBoostClassifier().load_model(str(dest(method, context)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phases", nargs="+", choices=("train", "val", "test", "fit"))
    for job in p.parse_args().phases:
        if job == "fit":
            fit()
        else:
            compile_group(job)
