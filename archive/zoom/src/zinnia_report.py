"""Recompute the best cost on every paired whole-book draw."""

import numpy as np

from .crocus import UNITS, valid
from .crocus_report import DRAWS, SEED, minima
from .zinnia import NAMES


def summary(books, alt, data, legacy, work, least, draws=DRAWS):
    n = len(books)
    idx = {(int(t["book"]), t["policy"]): t for t in data if t["method"] == alt}
    valid(len(idx) == len(NAMES) * n and n == len(set(books)))
    v = np.array([[[int(idx[i, k][u]) for u in UNITS] for k in NAMES] for i in books], dtype="d")
    valid(
        np.array_equal(v[:, :, 2], v[:, :, 0] * 64 + v[:, :, 1]) and (v >= least[:, None, :]).all()
    )
    for u in UNITS:
        valid(
            np.array_equal(v[:, NAMES.index("screen_" + u)], work[:, legacy.index("adaptive_" + u)])
        )
    names = legacy + list(NAMES)
    valid(len(names) == len(set(names)))
    rates = np.concatenate([work, v], axis=1)
    rng = np.random.default_rng(SEED)
    w = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), draws)])
    table = []
    for j, k in enumerate(NAMES):
        group = [idx[i, k] for i in books]
        valid(all(int(t["n"]) == 30 and int(t["peak"]) <= 224 for t in group))
        stats = {
            x: sum(int(r[x]) for r in group)
            for x in group[0]
            if x not in ("book", "method", "policy", "peak")
        }
        valid(np.array_equal([stats[u] for u in UNITS], v[:, j].sum(0)))
        table.append(dict(method=alt, policy=k, peak=max(int(r["peak"]) for r in group), **stats))
    paired = []
    existing = set(legacy)
    for i, unit in enumerate(UNITS):
        allcost = w @ np.ascontiguousarray(rates[:, :, i])
        mine = "full_" + unit
        own = allcost[:, names.index(mine)]
        choices = {
            "previous": existing,
            "single": {k for k in legacy if k.startswith("single_")},
            "adaptive": {"adaptive_" + unit},
            "first": {"first_" + unit},
            "pieces": {"pieces_" + unit},
            "shared": {"shared_" + unit},
            "differences": {"differences_" + unit},
            "ablations": {k for k in NAMES if not k.startswith("full_")},
            "all": set(names) - {mine},
        }
        for tag, pool in choices.items():
            valid(mine not in pool and pool.issubset(names))
            other, top, count = minima(names, allcost, pool.__contains__)
            delta = (other - own) / (n * 30)
            q = np.quantile(
                delta[1:], (0.025, 0.975, 0.025 / 3, 1 - 0.025 / 3, 0.025 / 15, 1 - 0.025 / 15)
            )
            paired.append(
                dict(
                    method=alt,
                    unit=unit,
                    subject=mine,
                    against=tag,
                    competitors=count,
                    top=top,
                    n=n * 30,
                    cost=int(own[0]),
                    rival=int(other[0]),
                    lower=int(least[:, i].sum()),
                    ratio=other[0] / own[0],
                    delta=delta[0],
                    lo=q[0],
                    hi=q[1],
                    sim_lo=q[2],
                    sim_hi=q[3],
                    all_lo=q[4],
                    all_hi=q[5],
                    positive=int((delta[1:] > 0).sum()),
                    draws=draws,
                    seed=SEED,
                )
            )
    return table, paired
