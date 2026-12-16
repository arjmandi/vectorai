"""Train the local alternatives without reading a test question or answer."""

import csv
import json
import sys
import time

import numpy as np
from catboost import CatBoostClassifier

from src.data import CACHE, OUT, RESULTS
from src.edge_data import digest
from src.fragment_rank import marks
from src.native import extension
from src.spectrum_reader import (
    CHEAP,
    DEPTH,
    FAMILIES,
    PLAIN,
    TARGET,
    Book,
    make_matrix,
)
from src.static_tables import Table
from src.vertex_data import TOTAL, text, titles
from src.vertex_study import verify

from .common import write
from .dictionary_fetch import HOME as DICT
from .dictionary_fetch import MANIFEST
from .volume_data import gold

HOME = CACHE / "spectrum"
SAVE = OUT / "spectrum"
ROOTS = ("sse", "shimmer")


def read(name):
    with (RESULTS / (name + ".csv")).open(newline="") as src:
        return list(csv.DictReader(src))


def inputs(split):
    if split not in TOTAL:
        raise ValueError("Check book split")
    for tag in (
        "SPECTRUM-PLAN",
        "SPECTRUM-MODELS",
        "RIVER-SERVICE",
        "COINCIDENCE_FIT",
        "VERTICES-" + split.upper() + "_ASK",
    ):
        verify(tag + ".sha256")
    for name, meta in json.loads(MANIFEST.read_bytes()).items():
        if name.split("/")[0] in ROOTS:
            p = DICT / name
            if p.stat().st_size != meta["bytes"] or digest(p) != meta["sha256"]:
                raise ValueError("Unexpected term model")
    records = read("vertices_" + split + "_ask")
    if len(records) != len(titles(split)):
        raise ValueError("Missing identities")
    for b, r in zip(titles(split), records, strict=True):
        if int(r["book"]) != b or digest(text(b)) != r["source"]:
            raise ValueError("Volume was changed")
    extension("spectrum")
    extension("coincidence")
    extension("river")


def tables():
    return {key: Table(DICT / key, key) for key in ROOTS}


def destination(kind):
    if kind not in FAMILIES:
        raise ValueError("Unexpected scorer")
    return SAVE / (kind + ".cbm")


def restore():
    verify("SPECTRUM-FITS.sha256")
    rows = read("spectrum_fits")
    if tuple(r["name"] for r in rows) != FAMILIES:
        raise ArithmeticError("Missing learner")
    out = {}
    for row in rows:
        k = row["name"]
        p = destination(k)
        if digest(p) != row["sha256"]:
            raise ArithmeticError("Unexpected learner")
        out[k] = CatBoostClassifier().load_model(str(p))
    return out


def fit_record(b):
    return HOME / ("train-" + str(b) + ".npz")


def package(panels):
    """Retain one copy per source feature, including the unrotated time-zero score."""
    out = {
        "plain": panels["close"][1],
        "rich": panels["slope"][1],
        "scalar": panels["sse"][1][-1:],
    }
    for k in FAMILIES:
        np.testing.assert_array_equal(panels[k][0], panels["word" if k in PLAIN else CHEAP][0])
        np.testing.assert_array_equal(design(k, out), panels[k][1])
    return out


def design(kind, tab):
    if kind in PLAIN:
        x = tab["plain"]
        return make_matrix(kind, x[:40], x[40:])
    x = tab["rich"]
    return make_matrix(kind, x[:44], x[44:78], tab["scalar"] if kind == "sse" else None, x[78:])


def examples():
    inputs("train")
    HOME.mkdir(exist_ok=True, parents=True)
    t = tables()
    rows = []
    for b in titles("train"):
        before = time.perf_counter()
        x = json.loads(text(b).read_bytes())
        q = x["questions"]
        host, _ = Book.write(x["docs"], t)
        thin = []
        broad = []
        values = []
        for s in q:
            panel = host.inputs(s)
            thin.append(panel["word"][0])
            broad.append(panel[TARGET][0])
            values.append(package(panel))
        # Join support addresses only after all features are available.
        a = gold(b)
        ia, ya, _ = marks(a, np.asarray(thin))
        ib, yb, _ = marks(a, np.asarray(broad))
        np.testing.assert_array_equal(ia, ib)
        out = {k: np.hstack([values[j][k] for j in ib]) for k in values[0]}
        out["a"] = ya.ravel()
        out["b"] = yb.ravel()
        if not all(np.isfinite(v).all() for v in out.values()):
            raise ArithmeticError("Corrupt training panel")
        path = fit_record(b)
        tmp = path.with_suffix(".stage.npz")
        np.savez(tmp, **out)
        tmp.replace(path)
        row = dict(
            book=b,
            questions=len(q),
            used=len(ib),
            pairs=yb.size,
            positive_plain=ya.sum(),
            positive_expanded=yb.sum(),
            source=digest(text(b)),
            truth=digest(text(b).with_name(f"evaluation-{b}.json")),
            sha256=digest(path),
            seconds=time.perf_counter() - before,
        )
        rows.append(row)
        print(b, len(ib), ya.sum(), yb.sum(), round(row["seconds"], 3), flush=True)
        del x, host, values, out
    if sum(r["questions"] for r in rows) != TOTAL["train"][0]:
        raise ArithmeticError("Changed training membership")
    write("spectrum_examples", rows)


def fit():
    inputs("train")
    verify("SPECTRUM-SAMPLES.sha256")
    SAVE.mkdir(exist_ok=True, parents=True)
    records = read("spectrum_examples")
    for b, r in zip(titles("train"), records, strict=True):
        if int(r["book"]) != b or digest(fit_record(b)) != r["sha256"]:
            raise ArithmeticError("Unexpected training file")
    rows = []
    for k in FAMILIES:
        before = time.perf_counter()
        samples = []
        labels = []
        for b in titles("train"):
            with np.load(fit_record(b), allow_pickle=False) as t:
                z = design(k, t)
                samples.append(z.T)
                labels.append(t["a" if k in PLAIN else "b"])
        x = np.ascontiguousarray(np.concatenate(samples))
        y = np.concatenate(labels).astype("i")
        del samples, labels
        term = "positive_plain" if k in PLAIN else "positive_expanded"
        if len(y) != sum(int(r["used"]) * DEPTH for r in records) or y.sum() != sum(
            int(r[term]) for r in records
        ):
            raise ArithmeticError("Label mismatch")
        start = time.perf_counter()
        net = CatBoostClassifier(
            iterations=210,
            depth=6,
            learning_rate=0.1,
            l2_leaf_reg=2,
            random_seed=724,
            thread_count=1,
            allow_writing_files=False,
            verbose=False,
        )
        net.fit(x, y)
        p = destination(k)
        net.save_model(str(p))
        end = time.perf_counter()
        rows.append(
            dict(
                name=k,
                n=len(y),
                positive=y.sum(),
                columns=x.shape[1],
                trees=net.tree_count_,
                load=start - before,
                training=end - start,
                bytes=p.stat().st_size,
                sha256=digest(p),
            )
        )
        print(k, x.shape, y.sum(), round(end - start, 3), flush=True)
        del x, y, net
    write("spectrum_fits", rows)


if __name__ == "__main__":
    {"examples": examples, "fit": fit}[sys.argv[1]]()
