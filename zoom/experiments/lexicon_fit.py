"""Retrain identical direct models with different term responses on earlier titles."""

import sys
import time

import numpy as np
from catboost import CatBoostClassifier, Pool

from src.fragment_rank import marks, sample
from src.library_search import MiniBook
from src.source_query import KINDS, LEARN, Terms, heat_dict, selected

from .common import write
from .dictionary_parity import load
from .lexicon_bank import HOME, SAVE, file
from .library_fit import path, reader
from .volume_data import full, gold, titles


def projection(j, model):
    return HOME / f"filter-{j}-{model}.npy"


def build(part):
    records = []
    for j in titles(part):
        b = MiniBook.load(path(j), "dense")
        for model in ("bge", "sse"):
            t = time.perf_counter()
            p = projection(j, model)
            np.save(p, heat_dict(b.bank[model]))
            records.append(
                dict(book=j, model=model, seconds=time.perf_counter() - t, bytes=p.stat().st_size)
            )
    write("lexicon_filter_" + part, records)


def assets(j, methods=KINDS):
    names = {selected(name)[0] for name in methods}
    b = MiniBook.load(path(j), "dense" if "bge" in names else "static")
    maps = {}
    heat = {}
    for method in methods:
        key, steps = selected(method)
        for t in steps:
            if (key, t) not in maps:
                maps[key, t] = np.load(file(j, key, t), mmap_mode="r")
        if (method == "diffuse" or method.endswith("_heat")) and key not in heat:
            heat[key] = np.load(projection(j, key))
    return Terms(b, maps, heat)


def outcome(j, k):
    return HOME / f"design-{j}-{k}.npz"


def samples():
    table = load("sse")
    records = []
    for j in titles("train"):
        t = time.perf_counter()
        b = assets(j)
        qs = full(j)["questions"]
        ref = gold(j)
        design = b.request(qs, table.encode(qs, True))
        for method in LEARN:
            ids, local = design.features(method)
            keep, hit, need = marks(ref, ids)
            pos, addr, w = sample(hit, seed=7231 + 17 * j)
            x = local.reshape(*ids.shape, -1)[keep[pos], addr]
            y = hit[pos, addr].astype("i")
            np.savez(outcome(j, method), x=x, y=y, w=w)
            records.append(
                dict(
                    method=method,
                    j=j,
                    n=len(keep),
                    eligible=(hit.sum(1) == need).sum(),
                    hits=int(hit.sum()),
                    needed=need.sum(),
                    positive=y.sum(),
                    samples=len(y),
                    features=x.shape[1],
                )
            )
        print("samples", j, round(time.perf_counter() - t, 3), flush=True)
    write("lexicon_train", records)


def dest(name):
    return SAVE / (name + ".cbm")


def pretrained(name):
    if name == "transfer":
        return reader("dense", True)
    if name in ("static_flat", "static"):
        return reader("static", name == "static")
    return CatBoostClassifier().load_model(str(dest(name)))


def train():
    rows = []
    for name in LEARN:
        arrays = []
        start = time.perf_counter()
        for j in titles("train"):
            p = outcome(j, name)
            with np.load(p) as v:
                arrays.append((v["x"], v["y"], v["w"]))
        x, y, w = [np.concatenate(g) for g in zip(*arrays, strict=True)]
        del arrays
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
        model.fit(Pool(x, label=y, weight=w))
        model.save_model(str(dest(name)))
        row = dict(
            model=name,
            n=len(y),
            features=x.shape[1],
            positive=y.sum(),
            mass=w.sum(),
            seconds=time.perf_counter() - start,
            bytes=dest(name).stat().st_size,
        )
        print(name, len(y), round(row["seconds"], 3), flush=True)
        rows.append(row)
    write("lexicon_fit", rows)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job in ("train", "val", "test"):
            build(job)
        else:
            {"samples": samples, "fit": train}[job]()
