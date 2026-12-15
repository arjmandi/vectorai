"""Train candidate fusion without using the learned adapter or the lexical fitting examples."""

import argparse
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from src.annotation import learn_inputs
from src.data import CACHE, OUT, RESULTS

from .common import write
from .relic_data import gold

HOME = CACHE / "novel_encoding"


def generate(book):
    with np.load(HOME / f"tail_{book}.npz") as f:
        need = f["rows"]
        ids = f["ids"]
        logits = f["logits"]
    with np.load(HOME / f"adapt_{book}.npz") as f:
        index = {v: i for i, v in enumerate(f["rows"])}
        query = f["query"][[index[i] for i in need]].astype("f")
        doc = f["doc"].astype("f")
        pos = f["start"] + 2
    n = int(pos[-1]) + 3
    for start in range(0, len(ids), 32):
        sl = slice(start, start + 32)
        raw = query[sl] @ doc.T
        pool, x, _ = learn_inputs(ids[sl], logits[sl], n, pos, raw)
        yield need[sl], pool, x


def build(ready=False):
    data = pd.read_csv(RESULTS / "relic_inventory.csv")
    group = data[data.tag == "extra"].iloc[10000:].groupby("book")
    targets = gold()
    saved = []
    records = []
    for title, g in group:
        dst = HOME / f"fusion_{title}.npz"
        if ready and not (HOME / f"adapt_{title}.npz").exists():
            continue
        if not dst.exists():
            t0 = time.perf_counter()
            feats = []
            labels = []
            rng = np.random.default_rng(744)
            for rows, pool, x in generate(title):
                a = np.array([targets[i]["repaired"] for i in rows])[:, None]
                b = a + np.array([targets[i]["count"] for i in rows])[:, None]
                label = np.stack(
                    [(pool - 2 <= a) & (b <= pool + 3), (pool >= a) & (pool < b)], axis=2
                )
                # Retain all positives and inverse-probability weight sampled background.
                any_hit = label.any(2)
                sel = (rng.random(pool.shape) < 0.16) | any_hit
                feats.append(x[sel])
                labels.append(label[sel])
            temp = dst.with_suffix(".temporary.npz")
            np.savez(
                temp,
                x=np.concatenate(feats),
                y=np.concatenate(labels),
                n=len(g),
                seconds=time.perf_counter() - t0,
            )
            temp.replace(dst)
        saved.append(dst)
        with np.load(dst) as z:
            records.append(
                dict(book=title, n=int(z["n"]), retained=len(z["y"]), seconds=float(z["seconds"]))
            )
        print(title, len(g), round(records[-1]["seconds"], 1), flush=True)
    if not ready:
        assert sum(d["n"] for d in records) == 14576
        write("annotation_fit_inputs", records)
    return saved


def fit(paths):
    start = time.perf_counter()
    x = np.concatenate([np.load(p)["x"] for p in paths])
    y = np.concatenate([np.load(p)["y"] for p in paths])
    w = np.where(y.any(1), 0.16, 1.0)
    log = []
    for j, key in enumerate(["cover", "center"]):
        model = CatBoostClassifier(
            iterations=435,
            depth=7,
            learning_rate=0.087,
            random_seed=374 + j,
            thread_count=2,
            allow_writing_files=False,
            verbose=False,
        )
        model.fit(x, y[:, j], sample_weight=w)
        save = OUT / f"annotation-{key}.cbm"
        model.save_model(str(save))
        log.append(
            dict(
                name=key,
                candidates=len(x),
                positives=y[:, j].sum(),
                features=x.shape[1],
                elapsed=time.perf_counter() - start,
                bytes=save.stat().st_size,
            )
        )
        print(log[-1], flush=True)
        write("annotation_train", log)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ready", action="store_true")
    args = p.parse_args()
    files = build(args.ready)
    if not args.ready:
        fit(files)
