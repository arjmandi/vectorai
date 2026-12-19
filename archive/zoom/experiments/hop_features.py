"""Freeze a common proposal pool before training, independent of evidence labels."""

import sys
import time

import numpy as np

from src.novel_hops import lexical, mixture, standard

from .address_data import Estimate
from .common import write
from .hop_data import HOME, chapter, titles

DEPTH = 32


def signals(i, wait=False):
    a = HOME / f"scores-{i}.npz"
    if a.exists():
        with np.load(a) as f:
            return dict(f)
    if wait:
        while not (HOME / f"colbert-{i}.npz").exists():
            time.sleep(5)
    source = chapter(i)
    t0 = time.perf_counter()
    x = lexical(source["docs"], source["questions"], Estimate())
    elapsed = time.perf_counter() - t0
    with np.load(HOME / f"bge-{i}.npz") as f:
        x.update(dense=f["scores"], raw=f["raw"] @ f["d"].T)
    with np.load(HOME / f"colbert-{i}.npz") as f:
        x["late"] = f["scores"]
    x["mixed"] = mixture(x)
    x["sparse_dense"] = standard(x["tfidf"]) + standard(x["dense"])
    x["bm_dense"] = standard(x["bm"]) + standard(x["dense"])
    x["full"] = np.argsort(-x["mixed"], axis=1, kind="stable")[:, :DEPTH]
    x["elapsed"] = elapsed
    temp = a.with_suffix(".temporary.npz")
    np.savez(temp, **x)
    temp.replace(a)
    return x


if __name__ == "__main__":
    rows = []
    for j in titles("all"):
        s = signals(j, "--wait" in sys.argv)
        row = dict(
            book=j, questions=len(s["full"]), candidates=s["full"].shape[1], seconds=s["elapsed"]
        )
        print(row, flush=True)
        rows.append(row)
    write("hop_features", rows)
