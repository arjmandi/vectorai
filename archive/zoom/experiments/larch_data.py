"""Reconstruct decisions for the training books with their own labels withheld from the heads."""

import json
import sys
import tempfile
from pathlib import Path
from time import perf_counter as clock

import numpy as np

from src.data import OUT, RESULTS
from src.grove import SOURCE
from src.guten import Shelf, check, nested
from src.guten_clauses import inputs as geometry
from src.guten_estimate import Examples, train
from src.pool_model import TreeSet
from src.sparse_model import LAYERS
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .guten_data import catalog, inputs
from .guten_enroll import stored, target_file
from .guten_reveal import join
from .pool_capture import load
from .pool_fit import examples, models
from .pool_views import stream
from .reader_replay import records
from .veto_views import arrays, save

FILE = OUT / "larch-folds.npz"


def groups():
    return [
        ([i for i in range(24) if i % 4 != k], [i for i in range(24) if i % 4 == k])
        for k in range(4)
    ]


def collect():
    records_by_book = {t["book"]: t for t in records("pool_capture")}
    fit = []
    for m, ref in zip(catalog("train"), records("guten_learning"), strict=True):
        check(
            m["split"] == "train"
            and m["book"] == ref["book"]
            and ref["sha"] == digest(target_file(m))
        )
        gold = stored(m)
        book = inputs(m)
        shelf = Shelf.build(book.chunks)
        _, tables = load(m, records_by_book[m["book"]])
        data = tables[SOURCE]
        lib = geometry(shelf)
        sample, _ = examples(shelf, lib, book, gold, data, SOURCE)
        fit.append((m, sample))
        print("fitting book", len(fit), m["book"], flush=True)
    check(len(fit) == 24)
    return fit, records_by_book


def fit_fold(root, fit, indices, fold):
    table = {}
    control = {}
    logs = []
    for key in LAYERS:
        k, t = key
        stream = Examples.join([fit[i][1][key] for i in indices])
        tree, stats = train(stream, t)
        table[k + "." + t] = dict(inputs=stream.names, model=tree.model_to_string())
        control[key] = (
            stream.names,
            stream.x,
            tree.predict(stream.x, num_threads=1, raw_score=True),
        )
        logs.append(dict(fold=fold, books=len(indices), kind=k, target=t, **stats))
    path = root / f"{fold}.json"
    path.write_text(json.dumps(dict(mode=SOURCE, weights=table), separators=(",", ":")))
    tree = TreeSet(path, SOURCE)
    for k, (names, x, expected) in control.items():
        check(np.array_equal(tree.predict(*k, names, x), expected))
    return tree, [dict(**r, sha=digest(path), bytes=path.stat().st_size) for r in logs]


def process(m, held, all_books, info, fold):
    _, tables = load(m, info)
    d = tables[SOURCE]
    book = inputs(m)
    shelf = Shelf.build(book.chunks)
    lib = geometry(shelf)
    gold = stored(m)
    records = []
    logs = []
    for name, obj in (("held", held), ("all", all_books)):
        values, stats = stream(obj, lib, book.questions, d, shelf.n)
        check(nested(values["starts"], shelf.n).all())
        y = gold.score(values["starts"])
        records.append(dict(initial=values["initial"], reply=values["reply"], hits=y))
        logs.append(
            dict(
                book=m["book"],
                fold=fold,
                heads=name,
                zero=int(y[:, 0].sum()),
                first=int(y[:, 1].sum()),
                eight=int(y[:, 8].sum()),
                full=int(y[:, -1].sum()),
                **stats,
            )
        )
    out = join(records)
    out.update(book=int(m["book"]), fold=fold, bill=d["reader_work"][:, :, 0])
    return out, logs


def check_data(d):
    check(set(d) == {"book", "fold", "initial", "reply", "hits", "bill"})
    check(
        d["book"].shape == (24,)
        and len(set(d["book"].tolist())) == 24
        and np.array_equal(d["fold"], np.arange(24) % 4)
    )
    for k in ("initial", "reply"):
        z = d[k]
        check(z.shape == (24, 2, 30, 32) and np.isfinite(z).all())
    y = d["hits"]
    check(y.shape == (24, 2, 30, 33, 3) and y.dtype == bool and np.all(y[..., 1:] >= y[..., :-1]))
    z = d["bill"]
    check(z.shape == (24, 30, 32) and z.dtype.kind in "iu" and 0 < z.min() <= z.max() <= 512)


def verify():
    check_seals("LARCH-PLAN", "LARCH-DATA-CODE", "LARCH-FOLDS")
    out = arrays(FILE)
    check_data(out)
    log = records("larch_training")
    check(len(log) == 48 and len(records("larch_folds")) == 24)
    for t in log:
        i = out["book"].tolist().index(int(t["book"]))
        j = ("held", "all").index(t["heads"])
        check(i % 4 == int(t["fold"]))
        for k, r in (("zero", 0), ("first", 1), ("eight", 8), ("full", 32)):
            check(int(t[k]) == out["hits"][i, j, :, r].sum())
    print("verified", len(out["book"]), out["hits"].shape, FILE.stat().st_size)


def main():
    check_seals(
        "LARCH-PLAN",
        "LARCH-DATA-CODE",
        "POOL-CORE",
        "POOL-FIT-CODE",
        "POOL-FIT",
        "POOL-OBSERVATIONS",
        "POOL-CAPTURE-CODE",
        "POOL-VIEWS-CODE",
        "GUTEN-LEARNING",
        "GUTEN-SUBJECT",
        "GUTEN-FIT-CODE",
        "GUTEN-CLAUSES",
    )
    check(
        not FILE.exists()
        and not any((RESULTS / f"larch_{k}.csv").exists() for k in ("folds", "training"))
    )
    start = clock()
    fit, corpus = collect()
    existing = models(SOURCE)
    result = {}
    config = []
    ledger = []
    with tempfile.TemporaryDirectory(prefix="larch-") as root:
        for fold, (index, outside) in enumerate(groups()):
            tree, log = fit_fold(Path(root), fit, index, fold)
            config.extend(log)
            for i in outside:
                check(i not in index and i not in result)
                m = fit[i][0]
                result[i], rows = process(m, tree, existing, corpus[m["book"]], fold)
                ledger.extend(rows)
            print("held out", fold, len(result), round(clock() - start, 3), flush=True)
    out = join([result[i] for i in range(24)])
    check_data(out)
    save(False, FILE, out)
    write("larch_folds", config)
    write("larch_training", ledger)
    print("complete", len(result), round(clock() - start, 3), FILE.stat().st_size)


if __name__ == "__main__":
    check(sys.argv[1:] in (["run"], ["verify"]))
    (main if sys.argv[1] == "run" else verify)()
