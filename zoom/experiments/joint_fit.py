"""Estimate anticipated overlap changes on earlier papers only."""

import time

import numpy as np
from catboost import CatBoostRegressor

from src.data import CACHE, OUT
from src.increments import lcs_gain
from src.joint import inputs, make
from src.overview import BUDGETS, overlap, tokens

from .scidata import load


def rows(r, rng):
    f = make(r["sentences"], r["title"])
    lens = f["lens"]
    init = inputs(f, [])
    for j, t in enumerate(r["targets"]):
        ref = tokens(t)
        if j == 0:
            y = np.array([overlap(s, ref)[2] for s in f["seq"]])
            yield j, init, y
            continue
        selected = []
        for _step in range([1, 5, 9][j]):
            available = lens <= BUDGETS[j] - sum(lens[selected])
            available[selected] = False
            ids = np.flatnonzero(available)
            if not len(ids):
                break
            gains = lcs_gain(f, selected, ref)
            y = gains / (lens + 5) ** 0.77
            x = inputs(f, selected) if selected else init
            if len(ids) > 40:
                # Do not let long papers dominate. Mix title-near and uniformly sampled sentences.
                useful = ids[np.argsort(-f["title"][ids])[:12]]
                subset = np.unique(np.r_[useful, rng.choice(ids, 32, replace=False)])
            else:
                subset = ids
            yield j, x[subset], y[subset]
            u = y + rng.normal(0, 0.08, len(y))
            if rng.random() < 0.30:
                u = f["title"] + f["lex"] * 12 + rng.random(len(y)) * 0.25
            selected.append(int(ids[u[ids].argmax()]))


def main():
    dataset = load("learn") + load("augment")
    start = time.perf_counter()
    files = []
    for base in range(0, len(dataset), 80):
        path = CACHE / f"joint-fit-{base}.npz"
        files.append(path)
        if path.exists():
            continue
        rng = np.random.default_rng(2027 + base)
        values = {k + str(j): [] for k in ["x", "y"] for j in range(3)}
        for r in dataset[base : base + 80]:
            for j, x, y in rows(r, rng):
                values["x" + str(j)].append(x)
                values["y" + str(j)].append(y)
        np.savez(path, **{k: np.concatenate(v).astype("f") for k, v in values.items()})
        print("writer", base, round(time.perf_counter() - start, 1), flush=True)
    for j in range(3):

        def stack(name, j=j):
            return np.concatenate([np.load(p)[name + str(j)] for p in files])

        x, y = stack("x"), stack("y")
        model = CatBoostRegressor(
            iterations=280,
            depth=7,
            learning_rate=0.11,
            random_seed=3410 + j,
            thread_count=4,
            allow_writing_files=False,
            verbose=False,
        )
        model.fit(x, y)
        model.save_model(str(OUT / f"joint-{j}.cbm"))
        print("fitted", j, x.shape, round(time.perf_counter() - start, 1), flush=True)
        del x, y


if __name__ == "__main__":
    main()
