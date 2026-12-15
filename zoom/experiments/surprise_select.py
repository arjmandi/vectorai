"""Select recognition laws from validation chapters. Avoid any reads of the test partition."""

import json
import time
from dataclasses import asdict
from itertools import product

import numpy as np

from src.data import OUT
from src.landmarks import LIMITS
from src.surprise import Batch, Chosen, Recipe

from .address_data import Estimate
from .address_select import Questions
from .common import write
from .story_data import ids

CONFIG = OUT / "recognition.json"
ADMITS = [
    "positive",
    "shared",
    "information",
    "informative",
    "signal",
    "contrast",
    "sqrt",
    "tfidfp",
    "tfidfgap",
    "specific",
    "residual",
    "bm",
    "tfidf",
]


def laws():
    yield Recipe("information", "odds", "binary", 0, "bernoulli")
    yield Recipe("tfidf", "tfidf", "log", 0, "cosine")
    yield Recipe()
    for order in ADMITS:
        for a, b, norm in [
            ("bm", "binary", "raw"),
            ("tfidf", "log", "cosine"),
            ("tfidf", "binary", "cosine"),
            ("odds", "binary", "bernoulli"),
            ("poisson", "term", "poisson"),
            ("tfidf", "log", "full"),
            ("poisson", "binary", "poisson"),
            ("rsj", "log", "cosine"),
            ("tfidf", "log", "raw"),
            ("bm", "log", "cosine"),
            ("tf", "log", "cosine"),
            ("lift", "binary", "cosine"),
            ("specific", "log", "full"),
        ]:
            yield Recipe(order, a, b, 0, norm)
    for order in ("positive", "shared", "tfidfp", "tfidf"):
        for (a, b), decay, (norm, gamma) in product(
            [
                ("tfidf", "log"),
                ("tfidf", "binary"),
                ("bm", "binary"),
                ("bm", "log"),
                ("lift", "log"),
                ("rsj", "binary"),
                ("square", "log"),
                ("specific", "log"),
                ("occurrence", "binary"),
                ("poisson", "log"),
            ],
            [0, 0.5, 1.5],
            [
                ("raw", 1),
                ("cosine", 1),
                ("cosine", 0.5),
                ("full", 0.5),
                ("full", 1),
                ("length", 0.25),
            ],
        ):
            yield Recipe(order, a, b, decay, norm, gamma)
        for (a, b), norm, center in product(
            [("bm", "binary"), ("tfidf", "log"), ("lift", "log"), ("tf", "binary")],
            ["white", "energy"],
            [0, 0.5, 1],
        ):
            yield Recipe(order, a, b, 0, norm, 1, center)
    for order in ("positive", "information"):
        for read in ("binary", "term", "sqrt"):
            for decay in (0, 0.5, 1):
                yield Recipe(order, "poisson", read, decay, "poisson")
        for a, b in [("bm", "binary"), ("tfidf", "log"), ("lift", "log")]:
            for knee, decay in product([16, 32, 144, 256], [0.25, 1.0]):
                yield Recipe(order, a, b, decay, "cosine", 1, 0, knee)


def assess(y, right):
    actual = y[:, np.arange(len(right)), right]
    top = y.max(2)
    return (actual == top) / (top[:, :, None] == y).sum(2)


def select():
    start = time.perf_counter()
    model = Estimate()
    cfg = list(dict.fromkeys(laws()))
    matrix = []
    print(len(cfg), flush=True)
    for bid in ids("val"):
        z = Questions("val", bid, model)
        if z.n < 2:
            continue
        engine = Batch(Chosen(z.d, z.pred), z.q)
        x = np.empty((len(cfg), len(LIMITS)))
        for j, policy in enumerate(cfg):
            x[j] = assess(engine.solve(policy), z.correct) @ z.weights
        matrix.append(x)
        print(bid, z.n, len(z.correct), round(time.perf_counter() - start, 1), flush=True)
        del engine, z
    a = np.mean(matrix, axis=0)
    assert np.isfinite(a).all() and (a >= 0).all() and (a <= 1.00001).all()
    objectives = dict(
        average=a[:, :-1].mean(axis=1),
        k64=a[:, 2],
        k144=a[:, 3],
        all=a[:, -1],
        stable=a[:, 2:].mean(axis=1) - np.maximum(0, -np.diff(a[:, 2:], axis=1)).sum(axis=1),
    )
    best = {}
    for key, v in objectives.items():
        j = int(np.argmax(v))
        best[key] = asdict(cfg[j])
        print(key, j, best[key], np.round(a[j], 4), flush=True)
    rows = [
        dict(
            id=i,
            **asdict(r),
            **{"top_" + k: v[i] for k, v in objectives.items()},
            **{"cap_" + str(n or 0): a[i, j] for j, n in enumerate(LIMITS)},
        )
        for i, r in enumerate(cfg)
    ]
    write("recognition_select", rows)
    CONFIG.write_text(json.dumps(best, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    select()
