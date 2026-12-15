"""Condition on alternative quotes. Expensive regressions are not needed to open a view."""

import argparse
import json
import time

import numpy as np
from catboost import CatBoost

from .common import write
from .edit_build import AREA, SPLITS, available
from .edit_fit import ALL, EDGES, NODES, filename


def read_model(head, j):
    model = CatBoost()
    model.load_model(str(filename(head, j)))
    scale = json.loads(filename(head, j, "json").read_text())["scale"]
    return model, scale


class Predictor:
    def __init__(self, names=ALL):
        self.model = {(name, j): read_model(name, j) for j in range(3) for name in names}

    def evaluate(self, head, j, x):
        model, scale = self.model[head, j]
        if len(x) == 0:
            return np.empty(0)
        return model.predict(x, thread_count=1) * scale

    def edits(self, head, j, z, select=None):
        x = np.concatenate([z.inputs(head, reverse, select) for reverse in (False, True)])
        y = self.evaluate(head, j, x)
        a, b = np.split(y, 2)
        return (a - b) / 2

    def chunk(self, head, j, rows):
        arrays = []
        sizes = []
        for r in rows:
            z = r.states[j]
            if head in NODES:
                arrays.append(z.x - z.x.mean(0) if head == "center" else z.x)
                sizes.append(len(z.x))
            else:
                arrays.append(z.inputs(head))
                arrays.append(z.inputs(head, True))
                sizes.append(len(z.overlap) * 2)
        y = self.evaluate(head, j, np.vstack(arrays))
        result = np.split(y, np.cumsum(sizes)[:-1])
        if head in EDGES:
            result = [(a - b) / 2 for a, b in (np.split(u, 2) for u in result)]
        return result


def cache(part, name):
    return AREA / f"predictions-{part}-{name}.npz"


def produce(part, predictor):
    docs = list(available([part]))
    result = []
    for head in ALL:
        cols = {}
        for j in range(3):
            start = time.perf_counter()
            pieces = []
            for k in range(0, len(docs), 24):
                pieces.extend(predictor.chunk(head, j, docs[k : k + 24]))
            seconds = time.perf_counter() - start
            count = sum(len(x) for x in pieces)
            cols[f"ptr{j}"] = np.r_[0, np.cumsum(list(map(len, pieces)))]
            cols[f"pred{j}"] = np.concatenate(pieces)
            if not np.isfinite(cols[f"pred{j}"]).all():
                raise ArithmeticError("Nonfinite prediction")
            single = max(
                np.max(np.abs(predictor.chunk(head, j, [docs[i]])[0] - pieces[i]), initial=0.0)
                for i in range(min(6, len(docs)))
            )
            if single > 1.0e-10:
                raise ArithmeticError("Inconsistent batch and single-document scores")
            result.append(
                dict(
                    part=part,
                    head=head,
                    level=j,
                    papers=len(docs),
                    n=count,
                    predictions=(1 + (head in EDGES)) * count,
                    seconds=seconds,
                    drift=single,
                )
            )
        np.savez(cache(part, head), ids=np.array([r.identifier for r in docs]), **cols)
        print(part, head, len(docs), round(sum(r["seconds"] for r in result[-3:]), 3), flush=True)
    return result


def predictions(part):
    before = None
    outputs = []
    for head in ALL:
        with np.load(cache(part, head)) as f:
            if before is None:
                before = f["ids"]
                outputs = [{} for _ in before]
            if not np.array_equal(before, f["ids"]):
                raise ValueError("Prediction groups differ")
            for j in range(3):
                ptr, y = f[f"ptr{j}"], f[f"pred{j}"]
                for i, (lft, rgt) in enumerate(zip(ptr[:-1], ptr[1:], strict=True)):
                    outputs[i].setdefault(head, []).append(y[lft:rgt])
    return list(zip(before, outputs, strict=True))


def run(phase):
    predictor = Predictor()
    rows = []
    for p in SPLITS[phase]:
        rows.extend(produce(p, predictor))
        write("edit_predict_" + phase, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["dev", "audit"])
    run(p.parse_args().phase)
