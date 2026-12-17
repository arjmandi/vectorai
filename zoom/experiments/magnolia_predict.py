"""Commit anonymous span hypotheses for three matched fits and direct question likelihood before grading any view."""

import sys
from time import perf_counter as clock

import numpy as np

from src.azalea_model import KERNELS, base_features
from src.guten_bank import assemble
from src.guten_clauses import describe
from src.guten_clauses import inputs as geometry
from src.guten_estimate import TARGETS, choice, join_outputs
from src.guten_features import feature_rows
from src.magnolia_model import interval_input, regional_input
from src.magnolia_words import METHODS
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .azalea_predict import fetch as previous
from .common import write
from .guten_data import require
from .magnolia_fit import FIT, Bundle, sources
from .magnolia_inputs import STORE
from .rooted_data import tab


def file(m):
    return STORE / (m["book"] + "-spans.npz")


def acquire(rows, cols, base, questions, d, slot, z, v, guard, word, models, method):
    t = describe(*base, questions, d, rows, cols, "reply")
    standard = base_features(t, guard, questions, rows)
    x = interval_input(t, rows, cols, slot, z, v, word, method, standard)
    return {tag: assemble((len(rows),), x, models.predict(method, tag, x)) for tag in KERNELS}


def predict(data, models, earlier, audit=False):
    m, d, z, v, slot, questions, shelf, guard, word, ll = data
    x = feature_rows(d)
    require(earlier["direct_exact_mass"].shape == (30, 8, 32))
    labels = {}
    top = {}
    for k in METHODS:
        f = regional_input(z, d, v, slot, word, ll, k, x)
        likelihood = join_outputs({tag: models.predict(k, tag, f) for tag in TARGETS})
        labels[k] = likelihood["mix"]
        top[k], _ = choice(labels[k], keep=8)
    offered = np.zeros(d["ids"].shape, bool)
    for k in METHODS:
        offered[np.arange(30)[:, None], top[k]] = True
    offered[np.arange(30)[:, None], z["keep"]] = True
    rows, cols = np.nonzero(offered)
    loc = np.full_like(offered, -1, dtype="i")
    loc[rows, cols] = np.arange(len(rows))
    bases = geometry(shelf)
    values = {}
    out = {}
    for method in METHODS:
        chosen = loc[np.arange(30)[:, None], top[method]]
        require((chosen >= 0).all())
        sets = acquire(rows, cols, bases, questions, d, slot, z, v, guard, word, models, method)
        if audit:
            # Remove the other reader's proposals. No exposure to their predictions.
            cut = np.zeros_like(offered)
            cut[np.arange(30)[:, None], top[method]] = True
            a, b = np.nonzero(cut)
            own = acquire(a, b, bases, questions, d, slot, z, v, guard, word, models, method)
            for tag in KERNELS:
                for key in ("mass", "extent", "kept", "size"):
                    require(np.array_equal(sets[tag][key][loc[a, b]], own[tag][key]))
        for tag in KERNELS:
            name = method + "_" + tag
            out[name + "_mass"] = sets[tag]["mass"][chosen]
            out[name + "_span"] = sets[tag]["extent"][chosen]
            values[name + "_kept"] = sets[tag]["kept"][chosen].mean()
        if method == "direct":
            regions = loc[np.arange(30)[:, None], z["keep"]]
            require(
                (regions >= 0).all()
                and np.array_equal(
                    slot[np.arange(30)[:, None], z["keep"]].ravel(), np.arange(len(ll))
                )
            )
            out["raw_exact_mass"] = sets["exact"]["mass"][regions]
            out["raw_exact_span"] = sets["exact"]["extent"][regions]
            out["raw_location"] = ll[:, 0].reshape(z["keep"].shape).astype(float)
            out["raw_ids"] = z["keep"]
        out[method + "_ids"] = top[method]
        out[method + "_location"] = np.take_along_axis(labels[method], top[method], axis=1)
    for t in ("location", "ids"):
        out["prior_" + t] = earlier["direct_" + t]
    for t in ("mass", "span"):
        out["prior_" + t] = earlier["direct_exact_" + t]
    for k in ("prior", "raw_exact", *(a + "_" + b for a in METHODS for b in KERNELS)):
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
    check_seals(
        "MAGNOLIA-FITTED",
        "MAGNOLIA-FORECAST-CODE",
        "MAGNOLIA-DECISION",
        "AZALEA-" + split.upper() + "-SPANS",
        "AZALEA-FORECAST-CODE",
    )
    require(digest(FIT) == tab("magnolia_fit")[0]["sha"])
    models = Bundle()
    start = clock()
    records = []
    for j, (data, base) in enumerate(
        zip(sources(split), tab("azalea_" + split + "_spans"), strict=True)
    ):
        m = data[0]
        out, info = predict(data, models, previous(m, base), j == 0)
        f = file(m)
        tmp = f.with_suffix(".stage.npz")
        np.savez_compressed(tmp, **out)
        tmp.replace(f)
        row = dict(
            book=m["book"],
            split=split,
            input=m["input"],
            previous=base["sha"],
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
    write("magnolia_" + split + "_spans", records)
    print("verified", split, len(records), sum(x["union"] for x in records))


if __name__ == "__main__":
    main(sys.argv[1])
