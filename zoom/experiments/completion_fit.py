"""Estimate the number of sources present, then integrate over the identity of a possible shared word."""

import sys
import time

import numpy as np
from catboost import CatBoostClassifier
from scipy.special import expit

from src.coalition import Distribution, descriptors, fit, weights
from src.fragment_rank import marks

from .common import write
from .fragment_design import ROOT, cache
from .fragment_fit import CROSS, prediction
from .hop_data import titles
from .path_design import location
from .volume_data import gold

L = 8


def path(name):
    return ROOT / f"belief-{name}.npz"


def tree(name):
    return ROOT / f"counts-{name}.cbm"


def inputs(name, j):
    z = np.load(prediction(name, j)).astype("d")
    with np.load(cache(j)) as f:
        ids = f["ids"]
        topic = f["weights"][:, :L].astype("d")
        df = f["df"][:, :L]
        membership = np.unpackbits(f["links"][:, :, :1], axis=2).astype(bool).transpose(0, 2, 1)
    with np.load(location(j)) as data:
        assert np.array_equal(data["ids"], ids)
        local = data["local"][:, :16].astype("f")
    if z.shape != ids.shape or L != membership.shape[1]:
        raise ValueError("Check score shapes")
    x, m, signals = descriptors(z, membership, topic, df)
    peak = np.sort(z, axis=1)[:, ::-1]
    strength = expit(peak)
    summary = np.concatenate(
        [
            local[:, 0],
            local[:, 1:5].mean(axis=1),
            local[:, 5:16].mean(axis=1),
            topic,
            df,
            peak[:, :10],
            strength[:, :10],
            (peak[:, :1] - peak[:, :10]),
            np.stack([strength[:, :k].sum(1) for k in (3, 5, 8, 16, 32, 64, 128, 512)], axis=1),
            signals[:, 1, 1, :11],
            signals[:, 1, 1:, :11].mean(1),
        ],
        axis=1,
    ).astype("f")
    return ids, summary, x, m, signals


def examples(name, j):
    if j not in titles("train"):
        raise ValueError("Unexpected estimation title")
    ids, s, x, m, features = inputs(name, j)
    ix, y, t = marks(gold(j), ids)
    return s[ix], x[ix], m[ix], features[ix], y, t


def run(names):
    log = []
    for name in names:
        start = time.perf_counter()
        s, x, m, f, y, t = map(
            np.concatenate, zip(*[examples(name, j) for j in titles("train")], strict=True)
        )
        before = time.perf_counter()
        joint = (5 * t + y.sum(1)).astype(int)
        cb = CatBoostClassifier(
            iterations=150,
            depth=5,
            learning_rate=0.07,
            random_seed=5632,
            border_count=64,
            thread_count=2,
            verbose=False,
            allow_writing_files=False,
            l2_leaf_reg=6.0,
        ).fit(s, joint)
        cb.save_model(str(tree(name)))
        clock = time.perf_counter()
        params = {}
        print(name, len(t), sum(t), y.sum(), len(cb.classes_), round(clock - start, 3), flush=True)
        for variant in ["single", "mixture"]:
            t1 = time.perf_counter()
            theta, stats = fit(x, m, f, y, t, null=variant == "single")
            record = dict(
                method=name,
                law=variant,
                n=len(s),
                sources=int(t.sum()),
                covered=int(y.sum()),
                absent=int((y.sum(1) == 0).sum()),
                classes=len(cb.classes_),
                open=before - start if variant == "single" else 0.0,
                count=clock - before if variant == "single" else 0.0,
                train=time.perf_counter() - t1,
                **stats,
            )
            params[variant] = theta
            print(record, flush=True)
            log.append(record)
        np.savez(path(name), **params)
        write("completion_fit", log)


class Reader:
    def __init__(self, name):
        if name not in CROSS:
            raise ValueError("No matching fitted law")
        self.name = name
        self.tree = CatBoostClassifier().load_model(str(tree(name)))
        with np.load(path(name)) as f:
            self.data = dict(f)

    def inputs(self, j):
        return inputs(self.name, j)

    def counts(self, s):
        probs = self.tree.predict_proba(s, thread_count=1)
        out = np.zeros((len(s), 5, 5))
        labels = self.tree.classes_.astype("i")
        out[:, labels // 5, labels % 5] = probs
        return out

    def forecast(self, base, count, variant="mixture"):
        _, _, x, m, f = base
        w, prior = weights(self.data[variant], x, m, f, null=variant == "single")
        return Distribution.from_components(w, count, prior)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        raise ValueError("This stage only accepts training data")
    run(CROSS)
