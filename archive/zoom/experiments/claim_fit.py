"""Learn an anchor coverage probability and a conditional offset on 51 training titles."""

import sys
import time

import numpy as np
from catboost import CatBoostClassifier

from src.claims import features, multiplicity
from src.coverage import OFFSETS
from src.data import CACHE, OUT

from .common import write


class Batch:
    def __init__(self, split):
        with np.load(CACHE / f"latent_{split}.npz") as f:
            self.data = {k: f[k] for k in f.files}
        self.name = split
        self.x = self.data["centers"]
        self.edges = self.data["edges"]
        tag = np.searchsorted(self.edges[1:], self.x, side="right")
        self.lo = self.edges[tag]
        self.hi = self.edges[tag + 1]
        self.start = self.data["target"]
        self.size = self.data["length"]
        self.groups = self.data["group"]
        self.i = np.arange(len(self.x))

    def inputs(self, m=256):
        d = self.data
        for low in range(0, len(self.x), m):
            b = slice(low, low + m)
            z = features(
                self.x[b], d["field"][b], d["work"][b], d["query"][b], self.edges, d["meta"]
            )
            yield b, z

    def labels(self):
        off = self.start[:, None] + 2 - self.x
        y = (off[:, :, None] == OFFSETS[None, None, :, 0]) & (
            self.size[:, None, None] == OFFSETS[None, None, :, 1]
        )
        return y.any(2), y.argmax(2)

    def estimate(self):
        with np.load(CACHE / f"claims_{self.name}.npz") as f:
            assert np.array_equal(f["centers"], self.x)
            return f["cover"], f["offset"], f["mult"]


def fit():
    p = Batch("fit")
    target, classes = p.labels()
    start = time.perf_counter()
    x = None
    for b, v in p.inputs():
        if x is None:
            x = np.zeros((*p.x.shape, v.shape[2]), dtype="f")
        x[b] = v
    print("prepared", x.shape, time.perf_counter() - start, flush=True)
    rows = []
    for tag in ["cover", "offset"]:
        start = time.perf_counter()
        if tag == "cover":
            feat = x.reshape(-1, x.shape[2])
            y = target.ravel().astype(int)
        else:
            feat = x[target]
            y = classes[target]
        model = CatBoostClassifier(
            iterations=350 if tag == "cover" else 220,
            depth=7 if tag == "cover" else 6,
            learning_rate=0.1,
            loss_function="Logloss" if tag == "cover" else "MultiClass",
            random_seed=8713,
            thread_count=3,
            allow_writing_files=False,
            verbose=50,
        )
        model.fit(feat, y)
        model.save_model(str(OUT / f"claims-{tag}.cbm"))
        rows.append(
            dict(
                tag=tag,
                rows=len(feat),
                cols=feat.shape[1],
                classes=len(np.unique(y)),
                seconds=time.perf_counter() - start,
            )
        )
        print("complete", rows[-1], flush=True)
    write("claims_fit", rows)


def apply(name):
    p = Batch(name)
    models = [
        CatBoostClassifier().load_model(str(OUT / f"claims-{m}.cbm")) for m in ("cover", "offset")
    ]
    cover = np.zeros(p.x.shape, dtype="f")
    offset = np.zeros((*p.x.shape, 15), dtype="f")
    mult = np.zeros_like(offset, dtype="i1")
    now = time.perf_counter()
    for b, x in p.inputs():
        for out, net in zip([cover, offset], models, strict=True):
            raw = net.predict(
                x.reshape(-1, x.shape[2]), prediction_type="RawFormulaVal", thread_count=3
            )
            out[b] = raw.reshape(out[b].shape)
        mult[b] = multiplicity(p.x[b], p.lo[b] + 2, p.hi[b] - 3)
    seconds = time.perf_counter() - now
    write(f"claims_{name}_reading", [dict(n=len(p.x), seconds=seconds, anchors=p.x.shape[1])])
    print("predicted", name, seconds, flush=True)
    np.savez(CACHE / f"claims_{name}.npz", centers=p.x, cover=cover, offset=offset, mult=mult)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "fit":
            fit()
        elif job in {"cal", "trial", "hold"}:
            apply(job)
        else:
            raise ValueError(job)
