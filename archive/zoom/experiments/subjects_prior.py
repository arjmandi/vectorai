"""Produce out-of-fold nomination scores on training books without in-sample tree logits."""

import time

import numpy as np
import torch
from catboost import CatBoostClassifier, Pool

from src.edge_data import digest
from src.role_features import HOME, combine
from src.vertex_data import titles
from src.vertex_study import verify

from .common import write
from .role_views import View, Writers, check, predict, rows, samples_file


def priorfile(b):
    if b not in titles("train"):
        raise ValueError("Training nominations only")
    return HOME / f"subjects-input-{b}.npz"


def fit(fold):
    start = time.perf_counter()
    if fold not in range(4):
        raise ValueError("Missing partition")
    training = []
    data = []
    for r in rows("train"):
        b = int(r["book"])
        if b % 4 == fold:
            continue
        path = samples_file(b)
        if digest(path) != r["sha256"]:
            raise ValueError("Changed inputs")
        with np.load(path, allow_pickle=False) as t:
            x = combine(t["base"], t["faces"])
            if x.shape != (int(r["examples"]), 160):
                raise ValueError("Check input width")
            data.append((x, t["y"], t["weight"]))
        training.append(b)
    if training != [b for b in titles("train") if b % 4 != fold]:
        raise ArithmeticError("Overlapping folds")
    x, y, w = (np.concatenate(v) for v in zip(*data, strict=True))
    model = CatBoostClassifier(
        iterations=210,
        depth=6,
        learning_rate=0.10,
        l2_leaf_reg=2,
        thread_count=2,
        random_seed=724,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(Pool(x, label=y, weight=w, thread_count=2))
    stop = time.perf_counter()
    return model, dict(
        fold=fold,
        books="-".join(map(str, training)),
        n=len(x),
        positive=y.sum(),
        width=x.shape[1],
        seconds=stop - start,
    )


def main():
    check("train")
    for item in ("SUBJECTS", "SUBJECTS-PRIOR", "ROLES-LEARN", "ROLES-SAMPLES"):
        verify(item + ".sha256")
    torch.set_num_threads(1)
    reader = Writers()
    design = []
    inputs = []
    for fold in range(4):
        tree, info = fit(fold)
        print("model", fold, round(info["seconds"], 2), flush=True)
        design.append(info)
        for b in titles("train"):
            if b % 4 != fold:
                continue
            t = time.perf_counter()
            book = View(b, reader)
            extra, width, role, _ = book.features("faces")
            s = predict(tree, combine(book.static, extra)).reshape(book.ids.shape)
            if (
                not np.isfinite(s).all()
                or list(width) != [1, 34, 70]
                or role.shape != (*s.shape, 4)
            ):
                raise ValueError("Invalid proposal scores")
            dst = priorfile(b)
            work = dst.with_suffix(".stage.npz")
            np.savez(work, ids=book.ids, words=book.cost, faces_relative=s, role_faces=role)
            work.replace(dst)
            inputs.append(
                dict(
                    book=b,
                    fold=fold,
                    queries=len(s),
                    entries=s.size,
                    seconds=time.perf_counter() - t,
                    sha256=digest(dst),
                )
            )
            print("book", b, s.shape, flush=True)
            del book
    if sum(t["queries"] for t in inputs) != 1643:
        raise ArithmeticError("Missing requests")
    write("subjects_prior", design)
    write("subjects_inputs", sorted(inputs, key=lambda r: r["book"]))


if __name__ == "__main__":
    main()
