"""Use article labels only as targets for the training stack, never for a held-out route."""

import sys
from itertools import batched
from time import perf_counter

import numpy as np
import orjson
import zstandard as zstd

from src.fact_codec import RELATIONS
from src.fact_history import Registry
from src.fact_read import Location, Request

from .common import write
from .fact_data import WORK
from .fact_encode import replay
from .fact_history import REGISTRY
from .fact_roster import checked, stream
from .two_load import load
from .two_titles import train

SEED = 77031
WIDTH = 30


def lexicon():
    with zstd.open(WORK / "phrases.zst", "rb") as f:
        return orjson.loads(f.read())


def gather(release):
    name = release + "_stack"
    start = perf_counter()
    reader = load(release, policy="full")[0]
    history = Registry.load(REGISTRY)
    keys = {h: i for i, (h, *_) in enumerate(stream(name, "sources"))}
    raw, ground, target, ids = [], [], [], []
    for k, batch in enumerate(batched(checked(name, "given"), 128)):
        panels = [p for p, _, _ in batch]
        tickets = [Request.from_question(p, f) for p, key, f in batch]
        items, _, _, inputs = reader.review(panels, [p.run("full", 0) for p in panels], record=True)
        for (i, j, _cue), field in zip(items, inputs, strict=True):
            p, key, f = batch[i]
            request = tickets[i][j]
            if request.name != p.titles[j]:
                raise ValueError("Check reading order")
            links = request.structure(history)
            raw.append(field)
            ground.append(links)
            target.extend(int((request.name, m) in key) for m in range(len(links)))
            ids.append((keys[request.h], RELATIONS.index(request.role), len(links)))
        if k % 30 == 0:
            print(name, k, len(ids), len(target), round(perf_counter() - start, 3), flush=True)
    file = WORK / f"{name}-calibration.npz"
    np.savez_compressed(
        file,
        prior=np.vstack(raw),
        static=np.vstack(ground),
        labels=np.array(target, "u1"),
        order=np.array(ids, "i"),
    )
    print(name, len(ids), len(target), round(perf_counter() - start, 3), flush=True)


def neural(release, method):
    name = release + "_stack"
    start = perf_counter()
    branch = replay(name, method)
    vocab = lexicon()
    texts = list(stream(name, "sources"))
    with np.load(WORK / f"{name}-calibration.npz") as f:
        ids = f["order"]
    rows = []
    for i, (a, r, n) in enumerate(ids):
        h, t, doc, marks = texts[a]
        if len(doc) != n or r not in marks:
            raise ValueError("Check archived writer")
        if i % 10000 == 0:
            print(method, i, round(perf_counter() - start, 3), flush=True)
        rows.append((a, r))
    # A linked article is an input to some phrase features, so repeat the nominations here.
    features = []
    index = 0
    for p, _key, frame in checked(name, "given"):
        for request in Request.from_question(p, frame):
            a, r = rows[index]
            if texts[a][0] != request.h or RELATIONS[r] != request.role:
                raise ValueError("Inconsistent title or channel")
            value = Location.fetch(branch, request, WIDTH)
            features.append(value.design(vocab))
            index += 1
        if index % 15000 < 2:
            print(name, method, index, round(perf_counter() - start, 3), flush=True)
    if index != len(rows):
        raise ValueError("Unexpected record count")
    inputs = np.vstack(features)
    np.savez_compressed(WORK / f"{name}-{method}-conditional.npz", features=inputs)
    print(name, method, index, inputs.shape, round(perf_counter() - start, 3), flush=True)


def specs(components):
    return () if components == "static" else components.split("+")


def label(release, components):
    return f"fact-{release}-" + components.replace("+", "_")


def fit(release, components):
    name = release + "_stack"
    with np.load(WORK / f"{name}-calibration.npz") as f:
        y = f["labels"].astype("i")
        sources = [f["prior"], f["static"]]
        for method in specs(components):
            with np.load(WORK / f"{name}-{method}-conditional.npz") as fields:
                sources.append(fields["features"])
    X = np.asfortranarray(np.column_stack(sources), dtype="f")
    if len(X) != len(y) or not np.isfinite(X).all():
        raise ValueError("Check calibration features")
    tag = label(release, components)
    result = train(X, y, tag, 390, 6, 0.118, SEED)
    write(tag.replace("-", "_") + "_fit", [result])
    print(result, flush=True)


if __name__ == "__main__":
    action = sys.argv[1]
    for edition in sys.argv[2:]:
        if action == "gather":
            gather(edition)
        else:
            if action.startswith("prepare_"):
                neural(edition, action.removeprefix("prepare_"))
            else:
                fit(edition, action)
