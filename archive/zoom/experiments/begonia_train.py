"""Train only on the sealed supervised partition, before opening development or test."""

import sys

import numpy as np

from src.begonia_fit import menu, train
from src.guten import check
from src.lavender_fit import Supervision
from src.sumac_data import table
from src.tulip import digest, save
from src.velocity_store import check_seals

from .begonia_source import HOME, data, output
from .lilac_inputs import dataset

PATH = HOME / "fits.npz"


def reopen():
    check_seals("BEGONIA-TRAINED")
    (r,) = table("begonia_model")
    check(digest(PATH) == r["sha"])
    with np.load(PATH) as z:
        a = dict(z)
    check(all(k.tag in a for k in menu()))
    return a


def execute(act):
    check(act in ("fit", "repeat"))
    check_seals(
        "BEGONIA-PLAN", "BEGONIA-EVIDENCE", "BEGONIA-SOURCE", "BEGONIA-OBJECTIVE", "BEGONIA-TRAIN"
    )
    y = Supervision.make(dataset("train"))
    models, notes = train(data("train"), y)
    check(PATH.exists() or act == "fit")
    sha = save(PATH, models)
    t = dict(
        sha=sha,
        rows=len(y.y) // 3,
        supported=int((y.y >= 0).sum() // 3),
        models=len(notes),
        size=PATH.stat().st_size,
    )
    output("fit", notes, act == "fit")
    output("model", [t], act == "fit")


if __name__ == "__main__":
    execute(*sys.argv[1:])
