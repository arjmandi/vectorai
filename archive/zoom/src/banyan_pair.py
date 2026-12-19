"""Literal and coordinate ceilings against full-strength matched direct totals."""

import numpy as np

from .azalea_compare import SCALES, SEED, weights
from .banyan import COLUMNS
from .guten import WIDTHS, check
from .ironwood_pair import envelope


def describe(y, g):
    totals = []
    for i, w in enumerate(WIDTHS):
        v = y[:, :, i].reshape(-1, len(COLUMNS))
        search = v[:, 3] > 0
        check((v[:, 8] <= search).all() and (v[:, 9] <= search).all())
        row = {k: int(v[:, j].sum()) for j, k in enumerate(COLUMNS)}
        row["max_choices"] = int(v[:, -1].max())
        row["max_lost"] = int(v[:, 10].max())
        row["max_nodes"] = int(v[:, 7].max())
        row["branched"] = int((v[:, 7] > 0).sum())
        row["not_found"] = int((search & (v[:, 0] == 0)).sum())
        row["old_menu"] = int(g["possible"][:, :, 1, i].sum())
        check(row["searched"] == row["forced_failure"] + row["branched"])
        check(row["hit"] == row["physical"] + row["moved"])
        check(row["physical"] + row["ineligible"] + row["searched"] == len(v))
        totals.append(dict(width=w, n=len(v), **row))
    return totals


def compare(y, g, d, past=None):
    check(np.array_equal(g["books"], d["books"]) and len(y) == len(g["books"]))
    n = len(y) * 30
    w = weights(len(y))
    size, top = envelope(d, past, w)
    a = w @ y[..., 0].sum(1)
    pairs = []
    for tag, ref, count in (
        ("positions", w @ y[..., 1].sum(1), 1),
        ("literal_menu", w @ g["possible"][:, :, 1].sum(1), 1),
        ("direct", top, size),
    ):
        dif = (a - ref) * (100 / n)
        diff = np.column_stack([dif, dif.mean(1)])
        q = np.quantile(diff[1:], [0.025, 0.975, 0.025 / 4, 1 - 0.025 / 4], axis=0)
        for j, k in enumerate(SCALES):
            pairs.append(
                dict(
                    against=tag,
                    methods=count,
                    level=k,
                    n=n * (3 if j == 3 else 1),
                    mine=int(a[0, j] if j < 3 else a[0].sum()),
                    rival=int(ref[0, j] if j < 3 else ref[0].sum()),
                    delta=float(diff[0, j]),
                    lo=float(q[0, j]),
                    hi=float(q[1, j]),
                    sim_lo=float(q[2, j]),
                    sim_hi=float(q[3, j]),
                    positive=int(np.sum(diff[1:, j] > 0)),
                    seed=SEED,
                    draws=len(w) - 1,
                )
            )
    return pairs
