"""Train expected query term frequencies by source statistics, with whole books held out."""

import json
import sys
import time

import numpy as np
from catboost import CatBoostRegressor

from src.data import OUT
from src.landmarks import Dictionary

from .common import write
from .story_data import HOME, ids, targets

MODEL = OUT / "chapter_terms.cbm"


def source(split, bid):
    entry = json.loads((HOME / f"{split}-{bid}.source").read_bytes())
    tokens = entry["text"].split()
    return [" ".join(tokens[a:b]) for a, b in entry["chapters"]]


def train():
    rng = np.random.default_rng(8648)
    fx = []
    fy = []
    fw = []
    t = time.perf_counter()
    reports = []
    for i, bid in enumerate(ids("train")):
        texts = source("train", bid)
        if len(texts) < 2:
            continue
        d = Dictionary.build(texts)
        probabilities = d.learn(targets("train", bid)["chapters"])
        samples = rng.choice(len(d.keys), min(len(d.keys), 2400), replace=False)
        fx.append(d.features[samples])
        fy.append(probabilities[samples])
        fw.append(np.full(len(samples), 1.0 / len(samples)))
        reports.append(
            dict(
                book=bid,
                chapters=len(texts),
                terms=len(d.index),
                records=len(d.keys),
                samples=len(samples),
            )
        )
        if i % 10 == 0:
            print("build", i, bid, len(d.keys), round(time.perf_counter() - t, 2), flush=True)
    net = CatBoostRegressor(
        iterations=200,
        depth=6,
        learning_rate=0.087,
        loss_function="MultiRMSE",
        allow_writing_files=False,
        thread_count=2,
        random_seed=145,
        verbose=50,
    )
    weight = np.concatenate(fw)
    y = np.vstack(fy)
    scale = y.std(0)
    ready = time.perf_counter()
    net.fit(np.vstack(fx), y / scale, sample_weight=weight / weight.mean())
    net.save_model(str(MODEL))
    np.save(MODEL.with_suffix(".npy"), scale)
    write("address_data", reports)
    write(
        "address_fit",
        [
            dict(
                books=len(fx),
                rows=len(y),
                features=fx[0].shape[1],
                prepare=ready - t,
                train=time.perf_counter() - ready,
                bytes=MODEL.stat().st_size + MODEL.with_suffix(".npy").stat().st_size,
            )
        ],
    )


class Estimate:
    def __init__(self):
        self.model = CatBoostRegressor().load_model(str(MODEL))
        self.scale = np.load(MODEL.with_suffix(".npy"))

    def __call__(self, d):
        return self.model.predict(d.features, thread_count=1) * self.scale


if __name__ == "__main__":
    for job in sys.argv[1:]:
        {"train": train}[job]()
