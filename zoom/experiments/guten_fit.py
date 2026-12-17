"""Fitting books only. Reopen every head and compare scores after serialization."""

import json
from collections import defaultdict
from time import perf_counter as clock

import numpy as np

from src.data import RESULTS
from src.guten import Shelf, check
from src.guten_clauses import CUTS, describe
from src.guten_clauses import inputs as geometry
from src.guten_estimate import INDEX, Examples, Models, candidates, condition, train
from src.guten_features import SOURCES, feature_rows
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .guten_capture import load
from .guten_data import ROOT, catalog, inputs
from .guten_enroll import stored, target_file
from .reader_replay import records

FILE = ROOT / "profiles.json"
PROFILE = ROOT / "offsets.npz"


def fitting():
    samples = defaultdict(list)
    times = []
    offsets = defaultdict(list)
    for m, signal in zip(catalog("train"), records("guten_learning"), strict=True):
        check(
            m["split"] == "train"
            and m["book"] == signal["book"]
            and signal["sha"] == digest(target_file(m))
        )
        t = clock()
        book = inputs(m)
        _, data = load(m)
        subject = stored(m)
        shelf = Shelf.build(book.chunks)
        u = clock()
        lib, d = geometry(shelf)
        v = clock()
        for k in SOURCES:
            x = feature_rows(data, k)
            item, active, pos = candidates(x, subject, data)
            for tag, rec in item.items():
                samples[k, tag].append(rec)
            if k in ("initial", "all"):
                offsets[k].append(pos[active])
            if k == "all":
                rows, cols = np.nonzero(active)
                goal = pos[rows, cols] + np.floor(x.anchor[rows, cols]).astype(int)[:, None]
        for key in CUTS:
            z = describe(lib, d, book.questions, data, rows, cols, key)
            samples[key, "extent"].append(condition(z, goal))
        error = z.inside(goal)
        minima = np.minimum.reduceat(error, np.r_[0, z.sizes.cumsum()[:-1]])
        times.append(
            dict(
                book=m["book"],
                order=len(times),
                locations=len(rows),
                spans=len(z.spans),
                exact=int((minima == 0).sum()),
                gap=int(minima.sum()),
                max=int(minima.max()),
                load=u - t,
                index=v - u,
                features=clock() - v,
                bytes=lib.bytes,
                terms=d.bytes,
            )
        )
        print("fitting", len(times), m["book"], len(rows), int((minima == 0).sum()), flush=True)
    check(len(times) == 24 and set(samples) == set(INDEX))
    return samples, times, {k: np.concatenate(v) for k, v in offsets.items()}


def run():
    check_seals(
        "GUTEN-FIT-CODE",
        "GUTEN-LEARNING",
        "GUTEN-CLAUSES",
        "GUTEN-FEATURES",
        "GUTEN-FORECAST",
        "GUTEN-RESOLUTION-RESULTS",
    )
    check(not (RESULTS / "guten_fit.csv").exists() and not FILE.exists() and not PROFILE.exists())
    samples, times, profiles = fitting()
    output = {}
    summary = []
    control = {}
    for k, t in INDEX:
        stream = Examples.join(samples[k, t])
        model, info = train(stream, t)
        raw = model.model_to_string()
        output[k + "." + t] = dict(inputs=stream.names, model=raw)
        summary.append(dict(source=k, target=t, **info, bytes=len(raw.encode())))
        control[k, t] = model.predict(stream.x, num_threads=1, raw_score=True)
        print(k, t, len(stream.x), round(info["seconds"], 3), round(info["loss"], 6), flush=True)
    f = FILE.with_suffix(".writing")
    f.write_text(json.dumps(output, separators=(",", ":")))
    bundle = Models(f)
    for k, t in INDEX:
        stream = Examples.join(samples[k, t])
        restored = bundle.predict(k, t, stream.names, stream.x)
        check(np.array_equal(restored, control[k, t]))
    with PROFILE.open("xb") as h:
        np.savez(h, **profiles)
    f.replace(FILE)
    files = [dict(name=p.name, sha=digest(p), bytes=p.stat().st_size) for p in (FILE, PROFILE)]
    write("guten_fit", summary)
    write("guten_fit_books", times)
    write("guten_weights", files)
    print("verified", len(summary), sum(x["bytes"] for x in files), sum(r["exact"] for r in times))


if __name__ == "__main__":
    run()
