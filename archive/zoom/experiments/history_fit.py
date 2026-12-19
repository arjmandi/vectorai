"""Causal document statistics and question-to-question propagation."""

import sys
import time

import numpy as np
from catboost import CatBoostClassifier

from src.acquire_rank import background, combine, expensive
from src.data import OUT
from src.history_field import enrich, sequence, stimulus

from .acquire_fit import sample, source
from .common import write
from .hop_data import titles

SOURCES = ("lex", "full")
KINDS = {"lex": ("lex", "late", "both"), "full": ("both",)}
MODES = ("stat", "once", "flow")


def memory(x, d, v, how, order=None, shuffle=None):
    if how not in SOURCES:
        raise ValueError(how)
    z = stimulus(x, d, v) if how == "full" else stimulus(x)
    return sequence(z, order=order, shuffle=shuffle)


def train_book(j):
    x, anchor, d, v, *_ = source(j)
    a, b, y, w = sample(j, x, d, v)

    def take(z, key):
        params = tuple(m[a] for m in background(z, anchor))
        return expensive(z[a, b, None], params, key)[:, 0]

    extra = []
    for how in SOURCES:
        mem, _ = memory(x, d, v, how)
        extra.extend(m[a, b] for m in mem)
        del mem
    return x[a, b], take(d, "dense"), take(v, "late"), y, w, *extra


def path(how, kind, mode):
    return OUT / f"past-{how}-{kind}-{mode}.cbm"


def fit():
    start = time.perf_counter()
    parts = []
    for j in titles("train"):
        parts.append(train_book(j))
        print("train", j, len(parts[-1][3]), round(time.perf_counter() - start, 1), flush=True)
    x, d, v, y, w, *extra = (np.concatenate(z) for z in zip(*parts, strict=True))
    del parts
    out = []
    for i, how in enumerate(SOURCES):
        for kind in KINDS[how]:
            local = combine(x, d, v, kind)
            for mode in MODES:
                t = time.perf_counter()
                z = enrich(local, extra[i * 3 : i * 3 + 3], mode)
                model = CatBoostClassifier(
                    iterations=245,
                    depth=6,
                    learning_rate=0.102,
                    l2_leaf_reg=6.0,
                    loss_function="Logloss",
                    random_seed=7954,
                    verbose=False,
                    allow_writing_files=False,
                    thread_count=2,
                    random_strength=0.5,
                    border_count=128,
                )
                model.fit(z, y, sample_weight=w / w.mean())
                dest = path(how, kind, mode)
                model.save_model(str(dest))
                out.append(
                    dict(
                        how=how,
                        kind=kind,
                        mode=mode,
                        n=len(y),
                        positive=int(y.sum()),
                        width=z.shape[1],
                        seconds=time.perf_counter() - t,
                        bytes=dest.stat().st_size,
                    )
                )
                print(out[-1], flush=True)
                del z
            del local
    write("history_fit", out)


if __name__ == "__main__":
    if sys.argv[1:] != ["fit"]:
        raise SystemExit("use fit")
    fit()
