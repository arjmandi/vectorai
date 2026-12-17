"""Train each static retriever on the same 24 fitting books."""

import json
from collections import defaultdict
from time import perf_counter as clock

import numpy as np

from src.data import RESULTS
from src.guten import Shelf, check
from src.guten_clauses import describe
from src.guten_clauses import inputs as geometry
from src.guten_estimate import Examples, candidates, condition, train
from src.radial_model import TreeSet, observations
from src.radial_rank import METHODS
from src.sparse_model import LAYERS, TARGETS
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .guten_data import catalog, inputs
from .guten_enroll import stored, target_file
from .radial_capture import load
from .radial_data import HOME
from .reader_replay import records


def file(mode):
    check(mode in METHODS)
    return HOME / (mode + "-profiles.json")


def models(mode):
    record = next(x for x in records("radial_weights") if x["mode"] == mode)
    path = file(mode)
    check(digest(path) == record["sha"] and path.stat().st_size == int(record["bytes"]))
    return TreeSet(path, mode)


def examples(shelf, lib, book, subject, values, mode):
    result = {}
    for k in ("initial", "read"):
        x = observations(values, mode, k)
        item, active, pos = candidates(x, subject, values)
        for tag in TARGETS:
            result[k, tag] = item[tag]
        if k == "read":
            rows, cols = np.nonzero(active)
            goal = pos[rows, cols] + np.floor(x.anchor[rows, cols]).astype(int)[:, None]
    check(subject.n == shelf.n and len(goal) > 0)
    for k in ("syntax", "reply"):
        clauses = describe(*lib, book.questions, values, rows, cols, k)
        result[k, "extent"] = condition(clauses, goal)
    error = clauses.inside(goal)
    smallest = np.minimum.reduceat(error, np.r_[0, clauses.sizes.cumsum()[:-1]])
    stats = dict(
        active=len(rows),
        covered=int(active.any(1).sum()),
        locations=len(clauses.spans),
        exact=int((smallest == 0).sum()),
        gap=int(smallest.sum()),
    )
    check(tuple(result) == LAYERS)
    return result, stats


def gather():
    samples = {k: defaultdict(list) for k in METHODS}
    logs = []
    inventory = {r["book"]: r for r in records("radial_capture")}
    for m, ref in zip(catalog("train"), records("guten_learning"), strict=True):
        check(
            m["split"] == "train"
            and m["book"] == ref["book"]
            and ref["sha"] == digest(target_file(m))
        )
        t = clock()
        subject = stored(m)
        book = inputs(m)
        shelf = Shelf.build(book.chunks)
        _, tables = load(m, inventory[m["book"]])
        lib = geometry(shelf)
        for name, data in tables.items():
            begin = clock()
            entry, bill = examples(shelf, lib, book, subject, data, name)
            logs.append(dict(book=m["book"], mode=name, **bill, seconds=clock() - begin))
            for k, rec in entry.items():
                samples[name][k].append(rec)
        print(len(logs), m["book"], round(clock() - t, 3), flush=True)
    check(len(logs) == 24 * len(METHODS))
    return samples, logs


def run():
    check_seals(
        "RADIAL-PLAN",
        "RADIAL-CORE",
        "RADIAL-LISTS",
        "RADIAL-LISTS-CODE",
        "RADIAL-CAPTURE-CODE",
        "RADIAL-OBSERVATIONS",
        "RADIAL-FIT-CODE",
        "RADIAL-VIEWS-PLAN",
        "SPARSE-FIT-CODE",
        "GUTEN-LEARNING",
        "GUTEN-SUBJECT",
        "GUTEN-FIT-CODE",
        "GUTEN-CLAUSES",
    )
    check(not (RESULTS / "radial_fit.csv").exists() and all(not file(k).exists() for k in METHODS))
    samples, lists = gather()
    heads, weights = [], []
    for name in METHODS:
        table, control = {}, {}
        for key in LAYERS:
            layer, criterion = key
            stream = Examples.join(samples[name][key])
            model, bill = train(stream, criterion)
            text = model.model_to_string()
            table[layer + "." + criterion] = dict(inputs=stream.names, model=text)
            heads.append(
                dict(mode=name, layer=layer, target=criterion, **bill, bytes=len(text.encode()))
            )
            control[key] = model.predict(stream.x, num_threads=1, raw_score=True)
            print(name, layer, criterion, len(stream.x), round(bill["loss"], 6), flush=True)
        path = file(name)
        temp = path.with_suffix(".writing")
        temp.write_text(json.dumps(dict(mode=name, weights=table), separators=(",", ":")))
        bundle = TreeSet(temp, name)
        for key in LAYERS:
            stream = Examples.join(samples[name][key])
            z = bundle.predict(*key, stream.names, stream.x)
            check(np.array_equal(z, control[key]))
        temp.replace(path)
        weights.append(dict(mode=name, sha=digest(path), bytes=path.stat().st_size))
    write("radial_fit", heads)
    write("radial_training", lists)
    write("radial_weights", weights)
    for k in METHODS:
        check(models(k).mode == k)
    print("verified", len(heads), sum(r["bytes"] for r in weights))


if __name__ == "__main__":
    run()
