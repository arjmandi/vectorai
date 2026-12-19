"""Cross-fit word estimates at each exposure resolution, using calibration labels only."""

import sys
from time import perf_counter as clock

import numpy as np

from src.azalea_words import FOLDS, diagnostics, targets
from src.magnolia_words import METHODS, estimate, gram, matrix, observation, weights
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .azalea_inputs import read as earlier
from .common import write
from .guten_data import catalog, require
from .guten_enroll import stored, target_file
from .magnolia_inputs import STORE
from .magnolia_read import read
from .rooted_data import tab

MODEL = STORE / "ridge.npy"


def file(m):
    return STORE / (m["book"] + "-word.npz")


def local(m, r):
    require(r["book"] == m["book"] and r["input"] == m["input"] and digest(file(m)) == r["sha"])
    with np.load(file(m)) as z:
        return z["word"], z["likelihood"]


def panels(split):
    check_seals(
        "MAGNOLIA-FIT",
        "MAGNOLIA-WORD-CODE",
        "AZALEA-WORD-CODE",
        "MAGNOLIA-READ-CODE",
        "AZALEA-" + split.upper() + "-CAPTURE",
        "MAGNOLIA-" + split.upper() + "-CAPTURE",
    )
    learning = None
    if split == "train":
        check_seals("GUTEN-LEARNING")
        learning = tab("guten_learning")
    for j, (m, v, w) in enumerate(
        zip(
            catalog(split),
            tab("azalea_" + split + "_capture"),
            tab("magnolia_" + split + "_capture"),
            strict=True,
        )
    ):
        _, old = earlier(m, v)
        record = read(m, w)
        require(
            v["source"] == w["source"]
            and all(np.array_equal(old[k], record[k]) for k in ("ptr", "hi", "lo", "keep"))
        )
        x = matrix(old.pop("values"), record.pop("words"))
        y = None
        if learning is not None:
            require(
                learning[j]["book"] == m["book"] and digest(target_file(m)) == learning[j]["sha"]
            )
            y = targets(record, stored(m))
        yield m, x, y, record, w["sha"]


def run(stage):
    start = clock()
    if stage == "fit":
        cov = [gram(x, y) for _, x, y, _, _ in panels("train")]
        require(len(cov) == 24)
        w = weights(cov)
        np.save(MODEL, w)
        write(
            "magnolia_ridge",
            [
                dict(
                    books=len(cov),
                    words=int(sum(c[0, 0] for c in cov)),
                    folds=FOLDS,
                    values=w.size,
                    sha=digest(MODEL),
                    seconds=clock() - start,
                )
            ],
        )
        print("fitted", w.shape)
        return
    check_seals("MAGNOLIA-RIDGE")
    require(digest(MODEL) == tab("magnolia_ridge")[0]["sha"])
    z = np.load(MODEL)
    info = []
    grade = []
    for j, (m, x, y, r, sig) in enumerate(panels(stage)):
        held = j % FOLDS if stage == "train" else -1
        word = estimate(x, z[held + 1])
        likelihood = observation(r)
        np.savez(file(m), word=word, likelihood=likelihood)
        row = dict(
            book=m["book"],
            input=m["input"],
            source=sig,
            split=stage,
            held=held,
            n=len(word),
            bytes=file(m).stat().st_size,
            sha=digest(file(m)),
        )
        a, b = local(m, row)
        require(np.array_equal(a, word) and np.array_equal(b, likelihood))
        info.append(row)
        if stage == "train":
            for k, entry in zip(METHODS, diagnostics(r, y, word), strict=True):
                entry["method"] = k
                grade.append(dict(book=m["book"], **entry))
        if (j + 1) % 6 == 0:
            print(stage, j + 1, round(clock() - start, 1), flush=True)
    write("magnolia_" + stage + "_words", info)
    if stage == "train":
        write("magnolia_diagnostic", grade)
    print("verified", stage, len(info), clock() - start)


if __name__ == "__main__":
    run(sys.argv[1])
