"""Preference learning over whole displays. Fit on ICLR only."""

import time

import numpy as np
from catboost import CatBoostRegressor
from rapidfuzz.distance import LCSseq

from src.data import CACHE, OUT
from src.overview import tokens
from src.views import Potential, summarize

from .scidata import load


def rewards(seqs, states, ref):
    labels = tokens(ref)

    def score(s):
        all_words = [t for i in s for t in seqs[i]]
        return (
            2 * LCSseq.similarity(all_words, labels) / (len(all_words) + len(labels))
            if labels
            else 0.0
        )

    return np.fromiter((score(s) for s in states), "f", count=len(states))


def prepare():
    start = time.perf_counter()
    docs = load("views_fit")
    assert len(docs) == 1536
    m = Potential(False)
    files = []
    for base in range(0, len(docs), 64):
        path = CACHE / f"view_fit_{base}.npz"
        files.append(path)
        if path.exists():
            continue
        values = {k + str(j): [] for k in ["x", "y", "w"] for j in range(3)}
        for r in docs[base : base + 64]:
            g, f = m.compile(r["sentences"], r["title"])
            for j, states in enumerate(g.vertices):
                x = summarize(f, states, j)
                y = rewards(f["seq"], states, r["targets"][j])
                # Within-paper centered score. A paper-wide constant cannot change
                # any choice. Give each paper one unit of total weight at each level.
                values["x" + str(j)].append(x)
                values["y" + str(j)].append(y - y.mean())
                values["w" + str(j)].append(np.full(len(y), 1.0 / len(y)))
        np.savez(path, **{k: np.concatenate(v) for k, v in values.items()})
        print(base + 64, round(time.perf_counter() - start, 1), flush=True)
    return files


def run():
    files = prepare()
    start = time.perf_counter()
    for j in range(3):
        data = [
            np.concatenate([np.load(path)[k + str(j)] for path in files]) for k in ["x", "y", "w"]
        ]
        x, y, w = data
        model = CatBoostRegressor(
            iterations=420,
            depth=7,
            learning_rate=0.087,
            random_seed=9451 + j,
            thread_count=2,
            allow_writing_files=False,
            verbose=False,
        )
        model.fit(x, y, sample_weight=w / w.mean())
        model.save_model(str(OUT / f"view-{j}.cbm"))
        print("fitted", j, len(y), round(time.perf_counter() - start, 1), flush=True)
        del x, y, w, data


if __name__ == "__main__":
    run()
