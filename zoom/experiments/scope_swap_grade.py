"""Reopen the four worlds only after their ungraded predictions are closed."""

import sys

import numpy as np

from src.scope_pair import OUT, check, emit, lock, read, save, stamp
from src.scope_size import SIZES
from src.scope_swap import measure, report, validate

PINS = (
    "SCOPE-SWAP-PLAN",
    "SCOPE-SIZE-PLAN",
    "SCOPE-SIZE-CODE",
    "SCOPE-SIZE-READ",
    "SCOPE-SWAP-CODE",
    "SCOPE-PAIR-PANELS",
    "SCOPE-PAIR-RESULTS",
)
FILE = OUT / "scope_pair_swap_passages.npz"


def run(stage, act):
    check(stage in ("measure", "report") and act in ("export", "verify", "replay"))
    lock(*PINS)
    with np.load(OUT / "scope_pair_passages.npz", allow_pickle=False) as z:
        base = dict(z)
    if stage == "measure":
        from .scope_pair_grade import targets
        from .scope_size_read import ungraded

        check(act != "replay")
        if act != "export":
            lock("SCOPE-SWAP-PASSAGES")
        x = ungraded(SIZES)
        (receipt,) = read("size_passes")
        for j, k in enumerate(("first", "second")):
            check(receipt[k] == stamp(dict(vals=x[j])))
        owners, labels, group = targets()
        y = measure(x, owners, labels, group, act == "verify")
        validate(y, base)
        save(FILE, y, act)
        print(act, stamp(y), len(y["size"]))
    else:
        lock("SCOPE-SWAP-PASSAGES")
        if act != "export":
            lock("SCOPE-SWAP-RESULTS")
        with np.load(FILE, allow_pickle=False) as z:
            p = dict(z)
        for key, rows in report(p, base).items():
            emit("swap_" + key, rows, act)
            print(key, act, len(rows))


if __name__ == "__main__":
    run(*sys.argv[1:])
