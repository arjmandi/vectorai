"""Fit from out-of-sample first-stage scores. Learn with and without article memory."""

import sys
from itertools import batched
from time import perf_counter

import numpy as np

from src.two_memory import Vocabulary
from src.two_refine import OBSERVED, refine, round16
from src.two_sentences import conditional
from src.two_titles import Network
from src.twowiki import HOME

from .common import write
from .two_titles import get, predict, tasks, train


def first(release):
    return get("sent-fit" if release == "apr" else "sent-dec-fit")


def gather(release):
    start = perf_counter()
    vocab = Vocabulary.load(release)
    initial = first(release)
    size = 0
    x, y = [], []
    for i, block in enumerate(batched(tasks("stack", release=release), 128)):
        entries = []
        for q, key in block:
            v = Network(q)
            names = {t for t, _ in key}
            ids = [idx for idx, t in enumerate(v.names) if t in names]
            if len(ids) != len(names) or len(names) < 2:
                continue
            f, addr = conditional(v, ids)
            entries.append((v, ids, round16(f), [a in key for a in addr]))
        scores = predict(initial, [u[2] for u in entries])
        for (v, ids, f, labels), logits in zip(entries, scores, strict=True):
            features = refine(v, ids, f, logits, vocab)
            if not np.isfinite(features).all():
                raise ValueError("Non-finite second stage")
            x.append(features)
            y.append(np.array(labels, "u1"))
            size += len(labels)
        if i % 30 == 0:
            print(release, i, size, features.shape[1], round(perf_counter() - start, 3), flush=True)
    file = HOME / f"level-{release}.npz"
    np.savez_compressed(file, x=np.vstack(x), y=np.concatenate(y))
    print("ready", release, size, round(perf_counter() - start, 3), flush=True)


def fit(release):
    with np.load(HOME / f"level-{release}.npz") as a:
        x = a["x"].astype("f", order="F")
        y = a["y"].astype("i")
    results = [
        train(x[:, :-OBSERVED], y, f"vocab-{release}", 315, 6, 0.114, 11076),
        train(x, y, f"lookup-{release}", 315, 6, 0.114, 11076),
    ]
    write("twowiki_refine_" + release, results)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        gather(job)
        fit(job)
