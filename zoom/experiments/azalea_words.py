"""Training inputs never contain labels from a book used as an evaluation fold."""

import sys
from time import perf_counter as clock

import numpy as np

from src.azalea_words import FOLDS, cross, diagnostics, fits, matrix, probe, targets
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .azalea_inputs import HOME, read
from .common import write
from .guten_data import catalog, require
from .guten_enroll import stored, target_file
from .rooted_data import tab

WEIGHTS = HOME / "words.npy"


def file(m):
    return HOME / (m["book"] + "-word.npy")


def load(m, r):
    require(m["book"] == r["book"] and m["split"] == r["split"] and digest(file(m)) == r["sha"])
    z = np.load(file(m))
    require(z.shape == (int(r["words"]), 3, 4) and z.dtype == np.float32 and np.isfinite(z).all())
    return z


def train():
    check_seals("AZALEA-TRAIN-CAPTURE", "GUTEN-LEARNING", "AZALEA-WORD-CODE", "AZALEA-WORDS")
    stats = []
    start = clock()
    for m, r, record in zip(
        catalog("train"), tab("azalea_train_capture"), tab("guten_learning"), strict=True
    ):
        require(
            m["split"] == "train"
            and m["book"] == record["book"]
            and digest(target_file(m)) == record["sha"]
        )
        meta, z = read(m, r)
        x = matrix(z["values"])
        y = targets(z, stored(m))
        stats.append(cross(x, y))
    require(len(stats) == 24)
    w = fits(stats)
    np.save(WEIGHTS, w)
    write(
        "azalea_ridge",
        [
            dict(
                books=len(stats),
                folds=FOLDS,
                words=int(sum(c[0, 0] for c in stats)),
                shape=w.size,
                seconds=clock() - start,
                sha=digest(WEIGHTS),
            )
        ],
    )
    print("fit", w.shape, clock() - start)


def main(split):
    if split == "fit":
        return train()
    if split not in ("train", "val", "test"):
        raise ValueError(split)
    check_seals("AZALEA-" + split.upper() + "-CAPTURE", "AZALEA-RIDGE", "AZALEA-WORD-CODE")
    if split == "train":
        check_seals("GUTEN-LEARNING")
    require(digest(WEIGHTS) == tab("azalea_ridge")[0]["sha"])
    fits = np.load(WEIGHTS)
    rows = []
    grade = []
    for j, (m, r) in enumerate(
        zip(catalog(split), tab("azalea_" + split + "_capture"), strict=True)
    ):
        start = clock()
        meta, z = read(m, r)
        hold = j % FOLDS if split == "train" else -1
        x = matrix(z["values"])
        b = probe(x, fits[1 + hold])
        used = clock() - start
        np.save(file(m), b)
        row = dict(
            book=m["book"],
            split=split,
            hold=hold,
            words=len(b),
            source=meta["sha"],
            sha=digest(file(m)),
            seconds=used,
        )
        require(np.array_equal(b, load(m, row)))
        if split == "train":
            require(digest(target_file(m)) == tab("guten_learning")[j]["sha"])
            grade.extend(
                dict(book=m["book"], **a) for a in diagnostics(z, targets(z, stored(m)), b)
            )
        rows.append(row)
        print(split, len(rows), len(b), round(used, 3), flush=True)
    write("azalea_" + split + "_words", rows)
    if split == "train":
        write("azalea_diagnostic", grade)
    print("verified", split, len(rows), sum(r["words"] for r in rows))


if __name__ == "__main__":
    main(sys.argv[1])
