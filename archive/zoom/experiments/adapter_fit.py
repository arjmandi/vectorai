"""Choose spectral filters using earlier query embeddings. No retrieval labels are read here."""

import json
import sys
import time
from itertools import product

import numpy as np

from src.data import CACHE, OUT
from src.query_field import Affine, Dynamics, compare, scatter

from .common import write
from .library_fit import path
from .library_route import HOME, original
from .library_scores import inputs
from .volume_data import titles

SAVE = OUT / "adapter"
TEMP = CACHE / "adapter"
LITERALS = (("raw", "bge"), ("bge", "raw"), ("sse", "raw"), ("sse", "bge"))
PLAN = SAVE / "projections.json"
FILTERS = [(t, 0.0) for t in (0.001, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)] + [
    (np.inf, h) for h in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
]


def vectors(part):
    if part == "train":
        _, qs, index = original(part)
        return inputs(part, qs, index, False)
    with np.load(HOME / f"queries-{part}.npz") as v:
        return {k: v[k] for k in v}


def docs(part, kind):
    for j in titles(part):
        with np.load(path(j)) as v:
            yield v["d_" + kind]


def save(tag, op):
    item = op.compact()
    np.savez(SAVE / (tag + ".npz"), w=item.w, b=item.b)


def load(tag):
    with np.load(SAVE / (tag + ".npz")) as v:
        return Affine(v["w"], v["b"])


def select():
    SAVE.mkdir(exist_ok=True)
    TEMP.mkdir(exist_ok=True)
    start = time.perf_counter()
    x = vectors("train")
    y = vectors("val")
    gram = scatter(docs("train", "bge"))
    np.save(TEMP / "training-geometry.npy", gram)
    records = []
    chosen = {}
    for source, target in LITERALS:
        avail = source != "sse"
        tag = source + "_" + target

        def score(op, y=y, target=target, tag=tag, source=source):
            return dict(tag=tag, **compare(op.compact().apply(y[source]), y[target], gram))

        if avail:
            op = Affine(np.eye(384), np.zeros(384))
            records.append(
                dict(**score(op), group="copy", identity=True, emphasis=0.0, time=0.0, penalty=0.0)
            )
        options = {}
        a = time.perf_counter()
        for identity in (True, False) if avail else (False,):
            model = Dynamics.fit(x[source], x[target], gram, identity)
            if identity:
                opt = model.answer(0.0, 0.0, 0.0)
                key = tag + "_shift"
                save(key, opt)
                row = dict(
                    **score(opt), group="shift", identity=True, emphasis=0.0, time=0.0, penalty=0.0
                )
                records.append(row)
                chosen[key] = row
            for mix, (t, eta) in product((0.0, 0.5, 1.0), FILTERS):
                op = model.answer(t, eta, mix)
                method = "flow" if not eta else "ridge"
                row = dict(
                    **score(op),
                    group=method,
                    identity=identity,
                    emphasis=mix,
                    time=float(t if np.isfinite(t) else -1),
                    penalty=eta,
                )
                records.append(row)
                for key in (method, "plain" if mix == 0 else "shape", "best"):
                    if key not in options or row["weighted"] < options[key][0]["weighted"]:
                        options[key] = (row, op)
        for k, (row, op) in options.items():
            save(tag + "_" + k, op)
            chosen[tag + "_" + k] = row
        print(
            tag,
            round(time.perf_counter() - a, 2),
            round(options["best"][0]["cosine"], 6),
            flush=True,
        )
    a = time.perf_counter()
    text = np.vstack(list(docs("train", "sse")))
    value = np.vstack(list(docs("train", "bge")))
    model = Dynamics.fit(text, value, gram)
    options = {}
    for mix, (t, eta) in product((0.0, 0.5, 1.0), FILTERS):
        op = model.answer(t, eta, mix)
        primary = op.compact().apply(y["sse"])
        for target in ("bge", "raw"):
            tag = "sse_" + target + "_book"
            row = dict(
                tag=tag,
                **compare(primary, y[target], gram),
                group="paragraph",
                identity=False,
                emphasis=mix,
                time=float(t if np.isfinite(t) else -1),
                penalty=eta,
            )
            records.append(row)
            if tag not in options or row["weighted"] < options[tag][0]["weighted"]:
                options[tag] = (row, op)
    for k, (row, op) in options.items():
        save(k, op)
        chosen[k] = row
    print("books", len(text), time.perf_counter() - a, time.perf_counter() - start, flush=True)
    PLAN.write_text(json.dumps(chosen, indent=2) + "\n")
    write("adapter_fit", records)


def check(part):
    assert part in ("val", "test", "test_masked")
    q = vectors(part)
    s = scatter(docs(part.split("_")[0], "bge"))
    chosen = json.loads(PLAN.read_bytes())
    rows = []
    for src, dst in LITERALS:
        for mode in ("copy", "shift", "plain", "shape", "ridge", "flow", "best", "book"):
            name = f"{src}_{dst}_{mode}"
            if mode == "copy" and src != "sse":
                v = q[src]
            elif name in chosen:
                v = load(name).apply(q[src])
            else:
                continue
            rows.append(
                dict(source=src, target=dst, method=mode, n=len(v), **compare(v, q[dst], s))
            )
    write(f"adapter_{part}_errors", rows)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "fit":
            select()
        else:
            check(job)
