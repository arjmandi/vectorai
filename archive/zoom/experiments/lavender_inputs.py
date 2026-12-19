"""Realign existing hidden outcomes as single-request scores. No new labeled decisions."""

import sys

import numpy as np

from src.guten import check
from src.lavender import HOME, compress, histories, path, reconstruct
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .common import write


def run(part, action):
    check_seals("LAVENDER-PLAN", "LAVENDER-CORE", "LAVENDER-INPUT-CODE")
    check(part in ("dev", "test") and action in ("export", "verify"))
    if action == "verify":
        check_seals("LAVENDER-" + part.upper() + "-SCORES")
    d = reconstruct(part)
    z = compress(d)
    w = d["words"]
    x = histories(z, w)
    check(np.all(np.diff(x, axis=1)[np.diff(w, axis=1) == 0] == 0))
    check(np.isfinite(x).all())
    for k in range(1, 4):
        check(np.array_equal(x[:, :k], histories(z[:, :k], w[:, :k])))
    HOME.mkdir(exist_ok=True, parents=True)
    file = path(part)
    check(action == "export" or file.exists())
    sha = save(file, d)
    v = d["score"]
    h = v.argmax(3)
    row = dict(
        part=part,
        n=len(v),
        distinct=len(v) + int((np.diff(w, axis=1) > 0).sum()),
        measured=v.size,
        models=v.shape[2],
        choices=h.size,
        disagreement=int((h[:, :, 1] != h[:, :, 2]).sum()),
        bytes=file.stat().st_size,
        sha=sha,
    )
    key = "lavender_" + part + "_scores"
    if action == "export":
        write(key, [row])
    check(table(key) == [{k: str(v) for k, v in row.items()}])
    print("verified", part, action, row, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
