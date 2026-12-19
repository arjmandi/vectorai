"""Learn on the first sixteen books. No passage or request labels in the prediction path."""

import sys
import time

import numpy as np
from catboost import CatBoostClassifier

from .common import write
from .facet_design import CACHE, load
from .hop_data import titles
from .hop_fit import fit, gather
from .volume_features import target

DIRECT = ("base", "level", "book", "topic")
MODES = {
    "raw192": ("base",),
    "leveled": ("base", "level"),
    "prominence": ("base", "level", "book"),
    "tagged": ("base", "topic"),
    "direct": DIRECT,
    "step": (*DIRECT, "once"),
    "coupled": (*DIRECT, "once", "joint"),
    "permuted": (*DIRECT, "once", "shuffle"),
}


def block(j, mode):
    names = MODES[mode]
    data = load(j, ["ids"] + [("joint" if k == "shuffle" else k) for k in names])
    ids = data.pop("ids")
    if "shuffle" in names:
        rng = np.random.default_rng(952103 + j)
        data["shuffle"] = gather(data.pop("joint"), np.argsort(rng.random(ids.shape), axis=1))
    z = np.concatenate([data[k] for k in names], -1)
    return z, ids


def examples(mode):
    count = 0
    all_titles = titles("train")
    width, length = 0, 0
    for j in all_titles:
        ids = load(j, ["ids"])["ids"]
        length += ids.size
    for j in all_titles:
        block_x, idx = block(j, mode)
        if not width:
            width = block_x.shape[2]
            x = np.empty((length, width), "f")
            y = np.empty(length, "i1")
        label = target(j, idx)
        keep = label >= 0
        start = count
        count += keep.sum()
        x[start:count] = block_x[keep]
        y[start:count] = label[keep]
    return x[:count], y[:count]


def path(mode):
    return CACHE / f"model-{mode}.cbm"


def train(modes):
    stats = []
    for mode in modes:
        t = time.perf_counter()
        x, y = examples(mode)
        received = time.perf_counter() - t
        start = time.perf_counter()
        model = fit(x, y)
        model.save_model(str(path(mode)))
        meta = dict(
            mode=mode,
            n=len(y),
            pos=int(y.sum()),
            cols=x.shape[-1],
            read=received,
            fit=time.perf_counter() - start,
            bytes=path(mode).stat().st_size,
        )
        stats.append(meta)
        del x, y
        print(mode, meta["pos"], round(meta["fit"], 2), flush=True)
        if list(modes) == list(MODES):
            write("facet_training", stats)


def predict(part):
    if part not in ("val", "test"):
        raise ValueError(part)
    models = {k: CatBoostClassifier().load_model(str(path(k))) for k in MODES}
    stats = []
    for j in titles(part):
        predicted = {}
        for name, model in models.items():
            t0 = time.perf_counter()
            x, idx = block(j, name)
            loaded = time.perf_counter() - t0
            raw = model.predict(
                x.reshape(idx.size, -1), prediction_type="RawFormulaVal", thread_count=2
            )
            predicted[name] = raw.reshape(idx.shape)
            stats.append(
                dict(
                    book=j,
                    mode=name,
                    n=len(idx),
                    loaded=loaded,
                    seconds=time.perf_counter() - t0 - loaded,
                )
            )
            del x
        np.savez(CACHE / f"fit-{j}.npz", **predicted)
        print(part, j, flush=True)
    write(f"facet_prediction_{part}", stats)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "fit":
            train(MODES)
        else:
            predict(job)
