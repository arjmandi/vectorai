"""Separate retrospective minimization of charges for the sealed actual outputs."""

import sys

import numpy as np

from src.data import OUT
from src.guten import check
from src.guten_acquire import pack
from src.guten_inspect import Answer
from src.velocity_store import check_seals
from src.veto import MODES, RATIOS, Path
from src.veto_bound import minimum

from .veto_views import SELECT, load, matrix, save, source

PATH = OUT / "veto-minimum.npz"


def path(v, i, u):
    a = MODES.index(u)
    ids = v["order"][i, a]
    return Path(
        Answer(v["start"][i, a], v["known"][i, a]), tuple(map(int, ids[ids >= 0])), 0, 0, 0, 0
    )


def record(q, public, t, bill):
    for name in SELECT:
        z = minimum(public, t, bill, q[name], RATIOS.get(name))

        def cost(j, b=bill):
            return b[list(j)].sum()

        check(cost(z.compulsory) <= cost(z.best) <= cost(z.shortened) <= cost(q[name].order))
        yield dict(
            required=pack(z.compulsory),
            short=pack(z.shortened),
            best=pack(z.best),
            low=cost(z.compulsory),
            reduced=cost(z.shortened),
            optimum=cost(z.best),
            nodes=z.states,
            edges=z.branches,
            tests=z.tests,
        )


def run(verify):
    check_seals("VETO-BOUND-CODE")
    if verify:
        check_seals("VETO-BOUND")
    v = load()
    out = []
    for book, j, _, batch in source():
        for i, (a, t, bill, _, _) in enumerate(batch):
            paths = {u: path(v, 30 * j + i, u) for u in SELECT}
            row = matrix(list(record(paths, a, t, bill)))
            out.append(row)
        print("checked", book, j + 1, "peak", max(b["nodes"].max() for b in out[-30:]))
    v = matrix(out)
    v["methods"] = np.array(SELECT)
    save(verify, PATH, v)


if __name__ == "__main__":
    check(sys.argv[1:] in (["export"], ["verify"]))
    run(sys.argv[1] == "verify")
