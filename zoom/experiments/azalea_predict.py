"""Commit anonymous span hypotheses for both matched readers before grading any view."""

import sys
from time import perf_counter as clock

import numpy as np

from src.azalea_model import KERNELS, MODES, base_features, regional, span_features
from src.guten_bank import assemble, restrict
from src.guten_clauses import describe
from src.guten_clauses import inputs as geometry
from src.guten_estimate import TARGETS, choice, join_outputs
from src.guten_features import feature_rows
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .azalea_fit import FIT, Bundle, readings
from .azalea_inputs import HOME
from .common import write
from .guten_data import require
from .guten_forecast import load
from .rooted_data import tab


def file(m):
    return HOME / (m["book"] + "-spans.npz")


def acquire(rows, cols, base, questions, d, slot, z, v, guard, models, method):
    t = describe(*base, questions, d, rows, cols, "reply")
    standard = base_features(t, guard, questions, rows)
    x = span_features(t, rows, cols, slot, z, v, method, standard)
    return {tag: assemble((len(rows),), x, models.predict(method, tag, x)) for tag in KERNELS}


def predict(data, models, audit=False):
    m, d, z, v, slot, questions, shelf, guard = data
    old, _ = load(m)
    record = restrict(old, "all")
    x = feature_rows(d)
    require(np.array_equal(old["parent"], d["parent"]))
    labels = {}
    top = {}
    for k in MODES:
        f = regional(z, d, v, slot, k, x)
        likelihood = join_outputs({tag: models.predict(k, tag, f) for tag in TARGETS})
        labels[k] = likelihood["mix"]
        top[k], _ = choice(labels[k], keep=8)
    prior = record["mix"]
    original = choice(prior, keep=8)[0]
    offered = np.zeros(d["ids"].shape, bool)
    for k in MODES:
        offered[np.arange(30)[:, None], top[k]] = True
    rows, cols = np.nonzero(offered)
    loc = np.full_like(offered, -1, dtype="i")
    loc[rows, cols] = np.arange(len(rows))
    bases = geometry(shelf)
    values = {}
    out = {}
    for method in MODES:
        chosen = loc[np.arange(30)[:, None], top[method]]
        require((chosen >= 0).all())
        sets = acquire(rows, cols, bases, questions, d, slot, z, v, guard, models, method)
        if audit:
            # Remove the other reader's proposals. No exposure to their predictions.
            cut = np.zeros_like(offered)
            cut[np.arange(30)[:, None], top[method]] = True
            a, b = np.nonzero(cut)
            own = acquire(a, b, bases, questions, d, slot, z, v, guard, models, method)
            for tag in KERNELS:
                for key in ("mass", "extent", "kept", "size"):
                    require(np.array_equal(sets[tag][key][loc[a, b]], own[tag][key]))
        for tag in KERNELS:
            name = method + "_" + tag
            out[name + "_mass"] = sets[tag]["mass"][chosen]
            out[name + "_span"] = sets[tag]["extent"][chosen]
            values[name + "_kept"] = sets[tag]["kept"][chosen].mean()
        out[method + "_ids"] = top[method]
        out[method + "_location"] = np.take_along_axis(labels[method], top[method], axis=1)
    out["prior_ids"] = original
    out["prior_location"] = np.take_along_axis(prior, original, axis=1)
    out["prior_mass"] = record["mass"][np.arange(30)[:, None], original]
    out["prior_span"] = record["extent"][np.arange(30)[:, None], original]
    require(np.array_equal(out["prior_ids"], np.argsort(-prior, kind="stable")[:, :8]))
    for k in ("prior", *(a + "_" + b for a in MODES for b in KERNELS)):
        s = out[k + "_span"]
        p = out[k + "_mass"]
        require(
            s.shape == (30, 8, 32, 2)
            and p.shape == (30, 8, 32)
            and np.allclose(p.sum(2), 1)
            and (p >= 0).all()
        )
        a, b = s[..., 0], s[..., 1]
        require(
            (a < b).all()
            and (shelf.ptr.searchsorted(a, "right") == shelf.ptr.searchsorted(b - 1, "right")).all()
        )
    return out, dict(union=len(rows), separate=int(audit), **values)


def fetch(m, r):
    require(m["book"] == r["book"] and m["input"] == r["input"] and digest(file(m)) == r["sha"])
    with np.load(file(m)) as a:
        return dict(a)


def main(split):
    if split not in ("val", "test"):
        raise ValueError(split)
    check_seals("AZALEA-FITTED", "AZALEA-FORECAST-CODE", "GUTEN-" + split.upper() + "-FORECASTS")
    require(digest(FIT) == tab("azalea_fit")[0]["sha"])
    models = Bundle()
    start = clock()
    records = []
    for j, data in enumerate(readings(split)):
        m = data[0]
        out, info = predict(data, models, j == 0)
        f = file(m)
        tmp = f.with_suffix(".stage.npz")
        np.savez_compressed(tmp, **out)
        tmp.replace(f)
        row = dict(
            book=m["book"],
            split=split,
            input=m["input"],
            n=30,
            **info,
            bytes=f.stat().st_size,
            seconds=clock() - start,
            sha=digest(f),
        )
        checked = fetch(m, row)
        require(
            checked.keys() == out.keys() and all(np.array_equal(checked[k], out[k]) for k in out)
        )
        records.append(row)
        print(split, j + 1, m["book"], row["union"], round(row["seconds"], 3), flush=True)
        start = clock()
    write("azalea_" + split + "_spans", records)
    print("verified", split, len(records), sum(x["union"] for x in records))


if __name__ == "__main__":
    main(sys.argv[1])
