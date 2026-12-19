"""Produce all word-level judges before any calculation with the source annotations."""

import sys
import time

import numpy as np
import torch

from src.edge_data import digest
from src.role_features import H, M, KEYS, WRITERS, LAYERS, HOME, combine
from src.vertex_data import titles, TOTAL
from src.vertex_study import verify

from .common import write
from .role_fit import restore
from .role_views import View, Writers, check, predict


def file(b):
    if b not in (*titles("val"), *titles("test")):
        raise ValueError("Check population")
    return HOME / f"scores-{b}.npz"


def validate(t, n, docs):
    if (
        t["ids"].shape != (n, M)
        or t["words"].shape != (n, M)
        or t["ids"].dtype.kind not in "ui"
        or t["words"].dtype.kind not in "ui"
        or np.any(t["words"] < 1)
        or np.any(np.diff(np.sort(t["ids"].astype(int), axis=1), axis=1) <= 0)
        or t["ids"].min() < 0
        or t["ids"].max() >= docs
    ):
        raise ValueError("Invalid address menu")
    for k in KEYS:
        if t[k].shape != (n, M) or not np.isfinite(t[k]).all():
            raise ValueError("Check logits")
    for w in WRITERS:
        votes = t["role_" + w]
        if votes.shape != (n, M, H) or not np.isfinite(votes).all():
            raise ValueError("Incorrect vote width")


def score(b, systems, trees):
    book = View(b, systems)
    n = len(book.ids)
    new = predict(trees["refit"], book.static).reshape(n, M)
    stats = []
    table = dict(ids=book.ids, words=book.cost, baseline=book.baseline, refit=new)
    for key in WRITERS:
        x, widths, votes, bill = book.features(key)
        table["role_" + key] = votes
        t = time.perf_counter()
        for layer, w in zip(LAYERS, widths, strict=True):
            f = key + "_" + layer
            z = combine(book.static, x[:, :w])
            table[f] = predict(trees[f], z).reshape(n, M)
        stats.append(dict(**bill, predict_three=time.perf_counter() - t))
    validate(table, n, len(book.p) - 1)
    target = file(b)
    temp = target.with_suffix(".stage.npz")
    np.savez(temp, **table)
    temp.replace(target)
    with np.load(target, allow_pickle=False) as t:
        for name, value in table.items():
            np.testing.assert_array_equal(t[name], value)
    meta = dict(
        **book.info,
        range_min=min(t.min() for k, t in table.items() if k in KEYS),
        range_max=max(t.max() for k, t in table.items() if k in KEYS),
        refit_max=float(np.max(np.abs(new - book.baseline))),
        sha256=digest(target),
    )
    return meta, stats


def main(split):
    if split not in ("val", "test"):
        raise ValueError("Wrong partition")
    check(split)
    verify("ROLES-SCORE.sha256")
    verify("ROLES-LEARN.sha256")
    if split == "test":
        for tag in ("ROLES-VAL", "ROLES-MENU", "ROLES-DECODER", "ROLES-CHOICES"):
            verify(tag + ".sha256")
    torch.set_num_threads(1)
    trees = restore()
    t = time.perf_counter()
    systems = Writers()
    rows = []
    work = []
    for b in titles(split):
        info, bill = score(b, systems, trees)
        rows.append(info)
        work.extend(bill)
        print(
            split,
            b,
            info["n"],
            round(info["delta"], 8),
            round(time.perf_counter() - t, 3),
            flush=True,
        )
    if tuple(sum(v[k] for v in rows) for k in ("n", "docs", "positions")) != TOTAL[split]:
        raise ArithmeticError("Panel mismatch")
    write("role_" + split + "_records", rows)
    write("role_" + split + "_features", work)


if __name__ == "__main__":
    main(sys.argv[1])
