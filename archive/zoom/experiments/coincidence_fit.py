"""Fit matched retrieval models with and without exact distinct term credit."""

import sys
from time import perf_counter as clock

import numpy as np
from catboost import CatBoostClassifier, Pool

from src.coincidence import columns
from src.coincident_reader import BAND, CONTEXT, FAMILY, GLOSS, METHODS, PositionBook
from src.coincident_text import Words, read_sparse
from src.fragment_rank import marks, sample
from src.library_search import MiniBook

from .coincidence_data import HOME, SAVE, file
from .common import write
from .dictionary_parity import load
from .lexicon_fit import projection
from .library_fit import path
from .volume_data import BASE, full, gold, titles


def assets(j, keys=FAMILY):
    use = set(keys)
    b = MiniBook.load(path(j), "dense" if use & CONTEXT else "static")
    return PositionBook(
        b,
        Words.load(file(j, "word")),
        read_sparse(file(j, "semantic")) if use & GLOSS else None,
        np.load(projection(j, "sse")) if use & BAND else None,
    )


def sample_file(j, key):
    return HOME / f"samples-{j}-{key}.npz"


def samples():
    tables = {k: load(k) for k in ("sse", "shimmer")}
    records = []
    for j in titles("train"):
        started = clock()
        host = assets(j)
        x = full(j)
        qs = x["questions"]
        data = gold(j)
        with np.load(BASE / f"bge-{j}.npz") as f:
            q = {
                "raw": f["raw"],
                "sse": tables["sse"].encode(qs, True),
                "gloss": tables["shimmer"].encode(qs, True),
            }
        assert len(q["raw"]) == len(qs)
        probe = host.request(qs, q)
        for key in FAMILY:
            a = probe.panel(key)
            keep, match, count = marks(data, a.ids)
            rows, cols, w = sample(match, seed=7231 + 17 * j)
            y = match[rows, cols].astype("i")
            idx = keep[rows] * a.ids.shape[1] + cols
            np.savez(sample_file(j, key), x=a.x[:, idx].T, h=a.extra[:, idx].T, w=w, y=y)
            records.append(
                dict(
                    book=j,
                    family=key,
                    n=len(keep),
                    pairs=len(y),
                    positive=y.sum(),
                    needed=count.sum(),
                    complete=(match.sum(1) == count).sum(),
                    cols=len(a.x),
                    extra=len(a.extra),
                )
            )
        print(j, len(qs), round(clock() - started, 3), flush=True)
    write("coincidence_samples", records)


def dest(name):
    return SAVE / (name + ".cbm")


def read(name):
    return CatBoostClassifier().load_model(str(dest(name)))


def train():
    rows = []
    for key in FAMILY:
        batch = []
        for j in titles("train"):
            with np.load(sample_file(j, key)) as f:
                batch.append([f[k] for k in ("x", "h", "y", "w")])
        x, h, y, w = [np.concatenate(g) for g in zip(*batch, strict=True)]
        del batch
        for method in METHODS:
            title = key + "_" + method
            start = clock()
            z = x if method == "direct" else np.concatenate([x, h[:, columns(method)]], axis=1)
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
            model.fit(Pool(z, label=y, weight=w))
            model.save_model(str(dest(title)))
            row = dict(
                model=title,
                n=len(y),
                features=z.shape[1],
                positive=y.sum(),
                mass=w.sum(),
                seconds=clock() - start,
                bytes=dest(title).stat().st_size,
            )
            rows.append(row)
            write("coincidence_fit", rows)
            print(title, len(y), round(row["seconds"], 3), flush=True)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        {"samples": samples, "fit": train}[job]()
