"""Frozen comparison of two, one and zero calls to the contextual query encoder."""

import sys
import time

import numpy as np

from src.library_direct import Scalar, leaf_bound, retrieve
from src.library_policy import rank_local
from src.library_search import MiniBook

from .adapter_fit import TEMP, load, vectors
from .common import write
from .library_fit import path, reader
from .library_report import Evaluation
from .library_route import original
from .library_scores import gate
from .volume_data import titles

SINGLE = ("copy", "shift", "best", "flow", "shape")
ALL = (
    "dual",
    "static",
    "sse_book",
    "sse_best",
    *(f"{key}_{t}" for key in ("raw", "bge") for t in SINGLE),
)
MAIN = "raw_best"
DEPTH = (1, 8, 32)
MASS = 0.9


def projections():
    return {
        f"{s}_{t}_{k}": load(f"{s}_{t}_{k}")
        for s, t in (("raw", "bge"), ("bge", "raw"), ("sse", "raw"), ("sse", "bge"))
        for k in (("best", "book") if s == "sse" else SINGLE[1:])
    }


def transform(tag, q, models):
    out = {"sse": q["sse"]}
    if tag == "dual":
        return {k: q[k] for k in ("sse", "raw", "bge")}
    if tag == "static":
        return out
    src, method = tag.split("_")
    for t in ("raw", "bge"):
        if t == src or method == "copy":
            out[t] = q[src]
        else:
            out[t] = models[f"{src}_{t}_{method}"].apply(q[src])
    return out


class Frozen:
    def __init__(self, part):
        self.items = [MiniBook.load(path(j), "dense") for j in titles(part)]
        self.origin = np.r_[0, np.cumsum([len(v.words) for v in self.items])]
        self.models = {"static": reader("static", False), "dense": reader("dense", True)}
        self.limit = {k: leaf_bound(v) for k, v in self.models.items()}
        self.maps = projections()

    def call(self, questions, q, tag, p):
        v = transform(tag, q, self.maps)
        style = "static" if tag == "static" else "dense"

        def lookup(j, rows):
            features = self.items[j].lookup(
                [questions[u] for u in rows],
                {k: t[rows] for k, t in v.items()},
                style,
                context=style == "dense",
            )
            return rank_local(features, self.models[style], self.origin[j])

        return retrieve(p, lookup, Scalar(1.0, 0.0), self.limit[style], mass=MASS)


def stage(part):
    phase = part.split("_")[0]
    stress = part.endswith("_masked")
    host = Frozen(phase)
    _, qs, _ = original(phase, stress)
    _, p, _ = gate(phase, stress)
    q = vectors(part)
    out = {}
    rows = []
    for tag in (
        ALL
        if not stress
        else ("dual", "static", "sse_best", "raw_copy", "raw_best", "bge_copy", "bge_best")
    ):
        before = time.perf_counter()
        z = host.call(qs, q, tag, p)
        end = time.perf_counter()
        out[tag] = z.ids
        print(tag, round(end - before, 3), flush=True)
        for k in DEPTH:
            goal = out["dual"][:, :k]
            a = z.ids[:, :k]
            lost = (~(goal[:, :, None] == a[:, None, :]).any(2)).sum(1)
            rows.append(
                dict(
                    method=tag,
                    n=len(qs),
                    depth=k,
                    seconds=end - before,
                    books=z.opened.mean(),
                    changed=(lost > 0).sum(),
                    missing=lost.sum(),
                    same_order=(goal == a).all(1).sum(),
                    overlap=1.0 - lost.mean() / k,
                )
            )
    np.savez(TEMP / f"retrieved-{part}.npz", **out)
    write(f"adapter_{part}_rank", rows)


def report(part):
    a = Evaluation(part.split("_")[0])
    with np.load(TEMP / f"retrieved-{part}.npz") as v:
        for k in v:
            a.evaluate(k, {d: v[k][:, :d] for d in DEPTH})
    a.finish("adapter_" + part, MAIN, extra=("dual", "static", "raw_copy"))


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("val", "test", "test_masked")
        stage(job)
        report(job)
