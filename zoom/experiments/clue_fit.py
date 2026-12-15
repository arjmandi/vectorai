"""Hold all candidate and training decisions fixed when adding local pooling signals."""

import sys
from time import perf_counter as clock

import numpy as np
from catboost import CatBoostClassifier, Pool

from src.clue_reader import ROLES, SUITES, Question, bank, features, signal
from src.clue_text import Sections
from src.coincident_reader import Panel
from src.fragment_rank import marks, sample

from .clue_data import HOME, SAVE, WIDTHS, path
from .coincidence_fit import assets
from .common import write
from .dictionary_parity import load
from .volume_data import BASE, full, gold, titles


def books(j):
    arrays = {}
    for d in WIDTHS:
        with np.load(path(j, d)) as f:
            arrays[d] = f["x"]
    return arrays, bank(Sections.read(path(j, "local")))


def vectors(j, qs, tables):
    q = {"sse": tables["sse"].encode(qs, True), "gloss": tables["shimmer"].encode(qs, True)}
    with np.load(BASE / f"bge-{j}.npz") as f:
        q["raw"] = f["raw"]
    local = None
    for d in WIDTHS:
        with np.load(path(j, str(d) + "q")) as h:
            q["table" + str(d)] = h["q"]
            if local is not None:
                assert np.max(abs(local - h["parts"])) < 2e-6
            local = h["parts"]
    q["local"] = local
    return q


def sample_path(j, key):
    return HOME / f"training-{key}-{j}.npz"


def file(key):
    return SAVE / (key + ".cbm")


def read(key):
    return CatBoostClassifier().load_model(str(file(key)))


def samples():
    tables = {k: load(k) for k in ("sse", "shimmer")}
    records = []
    for j in titles("train"):
        s = clock()
        host = assets(j)
        qs = full(j)["questions"]
        w, atom = books(j)
        vec = vectors(j, qs, tables)
        x = Question(host.request(qs, vec, False), w)
        truth = gold(j)
        for group in SUITES:
            v = x.panel(group)
            keep, match, count = marks(truth, v.ids)
            rows, cols, weight = sample(match, seed=7231 + 17 * j)
            y = match[rows, cols].astype("i")
            idx = keep[rows] * v.ids.shape[1] + cols
            peak = signal(atom, vec["local"], v.ids)
            assert np.isfinite(peak).all()
            np.savez(
                sample_path(j, group),
                x=v.x[:, idx],
                extra=v.extra[:, idx],
                peak=peak[:, idx],
                y=y,
                w=weight,
            )
            records.append(
                dict(
                    book=j,
                    group=group,
                    n=len(keep),
                    pairs=len(y),
                    positive=y.sum(),
                    needed=count.sum(),
                    complete=(match.sum(1) == count).sum(),
                )
            )
        print("sample", j, len(qs), round(clock() - s, 3), flush=True)
    write("clue_samples", records)


def fit():
    records = []
    for suite in SUITES:
        parts = []
        for j in titles("train"):
            with np.load(sample_path(j, suite)) as f:
                parts.append([f[k] for k in ("x", "extra", "peak", "y", "w")])
        x, ex, p, y, w = [np.concatenate(z, axis=-1) for z in zip(*parts, strict=True)]
        del parts
        v = Panel(None, x, ex)
        for role in ROLES:
            key = suite + "_" + role
            s = clock()
            z = features(v, role, p).T
            tree = CatBoostClassifier(
                iterations=210,
                depth=6,
                learning_rate=0.10,
                l2_leaf_reg=2,
                thread_count=2,
                random_seed=724,
                allow_writing_files=False,
                verbose=False,
            )
            tree.fit(Pool(z, label=y, weight=w))
            tree.save_model(str(file(key)))
            elapsed = clock() - s
            records.append(
                dict(
                    model=key,
                    n=len(y),
                    features=z.shape[1],
                    positive=y.sum(),
                    mass=w.sum(),
                    seconds=elapsed,
                    bytes=file(key).stat().st_size,
                )
            )
            write("clue_fits", records)
            print("trained", key, len(y), round(elapsed, 2), flush=True)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        {"samples": samples, "fit": fit}[job]()
