"""Data-only compilation, using shared public tables. No relevance labels here."""

import argparse
import time

import numpy as np
from catboost import CatBoostClassifier

from src.data import CACHE, OUT
from src.dictionary_index import BLOCKS, TABLES, Listing, StaticBook

from .common import write
from .dictionary_parity import load
from .hop_data import titles
from .volume_data import BASE, full

STORE = CACHE / "dictionaries" / "score"
FOLDER = OUT / "dictionary"


def table_set():
    return {k: load(k) for k in TABLES}


def fitted(j=-1):
    skip = j % 4 if j in titles("train") else -1
    return dict(
        lex=CatBoostClassifier().load_model(str(OUT / "acquire-lex.cbm")),
        feedback=CatBoostClassifier().load_model(str(BASE / f"topic-lex-{skip}.cbm")),
    )


def path(j):
    return STORE / f"inputs-{j}.npz"


def read(j, blocks=BLOCKS, controls=False):
    with np.load(path(j)) as v:
        raw = {k: v[k] for k in blocks}
        ranks = {k.removeprefix("ref_"): v[k] for k in v.files if controls and k.startswith("ref_")}
        return Listing(v["ids"], raw, ranks)


def one(j, tables, smoke=False):
    start = time.perf_counter()
    x = full(j)
    book = StaticBook(x, tables)
    mid = time.perf_counter()
    models = fitted(j)
    prompts = x["questions"][:4] if smoke else x["questions"]
    out = []
    for left in range(0, len(prompts), 16):
        out.append(book.request(prompts[left : left + 16], tables, models, True))
    read = time.perf_counter()
    features = {k: np.concatenate([a.raw[k] for a in out]) for k in BLOCKS}
    refs = {"ref_" + k: np.concatenate([a.controls[k] for a in out]) for k in out[0].controls}
    data = dict(ids=np.concatenate([a.ids for a in out]), **features, **refs)
    if not smoke:
        np.savez(path(j), **data)
    t = time.perf_counter()
    stats = dict(
        book=j,
        questions=len(prompts),
        docs=len(book.text.docs),
        groups=len(book.pieces),
        columns=sum(v.shape[2] for v in features.values()),
        controls=len(refs),
        width=data["ids"].shape[1],
        top=book.heat.scale,
        write=mid - start,
        read=read - mid,
        dump=t - read,
        bytes=sum(q.nbytes for q in data.values()),
    )
    print(j, len(prompts), round(mid - start, 4), round(read - mid, 4), stats["bytes"], flush=True)
    return stats


def main(args):
    STORE.mkdir(exist_ok=True, parents=True)
    tables = table_set()
    for part in args.splits:
        if part == "smoke":
            print(one(0, tables, True), flush=True)
            continue
        rows = []
        for j in titles(part):
            rows.append(one(j, tables))
            write("dictionary_data_" + part, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("splits", nargs="+", choices=["smoke", "train", "val", "test"])
    main(p.parse_args())
