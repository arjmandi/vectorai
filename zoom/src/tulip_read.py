"""Connect the sealed input grid and predictions. No text or references are loaded."""

import csv

import numpy as np

from .petal import check
from .petal_store import response
from .tulip import COUNTS, ROOT, digest, path

CAP = 768
EXPANSION = 4096


def read(name):
    with (ROOT / "results" / ("tulip_" + name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def samples(lengths):
    # First, shortest and longest prompt in every book. Ties use the first occurrence.
    x = np.asarray(lengths, dtype="i")
    check(x.ndim == 1 and len(x) > 0 and x.min() > 0)
    return np.unique([0, int(x.argmin()), int(x.argmax())])


def inventory(split):
    inputs = read("inputs_" + split)
    check(len(inputs) == len(set(x["book"] for x in inputs)) == COUNTS[split])
    check(
        all(
            x["split"] == split and int(x["questions"]) == 30 and int(x["cores"]) == 240
            for x in inputs
        )
    )
    return inputs


def reopen(r, out):
    check(r["split"] == out["split"] and r["book"] == out["book"] and r["sha"] == out["input"])
    check(r["tokens"] == str(out["logical"]) and r["prompts"] == str(out["prompts"]))
    n = int(r["prompts"])
    y = response(path(r["book"], "scores"), out, (n, 28, 2))
    source = path(r["book"], "raw")
    check(digest(source) == r["sha"])
    with np.load(source) as z:
        items = z["items"]
        edges = z["edges"]
    check(items.shape == (n, 7) and edges.shape == (241,) and edges[0] == 0 and edges[-1] == n)
    check((np.diff(edges) >= 2).all() and (items[:, 6] >= 0).all() and (items[:, 6] <= 2).all())
    return items, edges, y
