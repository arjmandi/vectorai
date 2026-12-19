"""Public numerical contrasts for acquisition cost. Whole-book paired uncertainty."""

import numpy as np

from .azalea_compare import DRAWS, SEED, weights
from .guten import check
from .verbena_limit import NAMES as PROOF
from .verbena_order import FIXED, NAMES, PRICE, TARGETS, WIN

CONDITIONS = ("all", "many", "few", "diffuse", "concentrated")
CHARGES = PRICE[:3]
POLICIES = (*NAMES, *PROOF, "combined")


def subset(lookup, physical):
    check(lookup.ndim == 3 and lookup.shape[2] == 3 and physical.shape == lookup.shape[:1])
    broad = physical >= 60
    diffuse = np.array(
        [all(3 * np.bincount(column).max() < lookup.shape[1] for column in row.T) for row in lookup]
    )
    return np.column_stack([np.ones(len(lookup), bool), broad, ~broad, diffuse, ~diffuse])


def charges(cost, limits, combined, flags):
    m = len(cost)
    check(cost.shape == (m, 2, len(NAMES), len(PRICE)) and limits.shape == (m, 2, len(PROOF), 2))
    check(combined.shape == (m, 2, 2) and flags.shape == (m, len(CONDITIONS)))
    check((combined <= cost[:, :, :, :2].min(2)).all() and (combined >= limits[:, :, -1]).all())
    q = np.zeros((m, 2, len(POLICIES), 3), "i8")
    q[:, :, : len(NAMES)] = cost[..., :3]
    q[:, :, len(NAMES) : -1, :2] = limits
    q[:, :, -1, :2] = combined
    return np.einsum("ni,njhk->ijhk", flags, q)


def validate(totals, counts):
    n = len(totals)
    check(
        counts.shape == (n, len(CONDITIONS)) and (counts >= 0).all() and (counts[:, 0] == 30).all()
    )
    check(totals.shape == (n, len(CONDITIONS), 2, len(POLICIES), 3) and (totals >= 0).all())
    for y in (totals, counts):
        for j in (1, 3):
            check(np.array_equal(y[:, 0], y[:, j] + y[:, j + 1]))
    check((totals[:, :, :, -1, :2] <= totals[:, :, :, : len(NAMES), :2].min(3)).all())


def band(y):
    return np.quantile(y[1:], (0.025, 0.975))


def compare(totals, counts):
    validate(totals, counts)
    n = len(totals)
    check(n == 60)
    b = weights(n)
    out = []
    summaries = []
    fixed = [POLICIES.index(k) for k in FIXED]
    for j, part in enumerate(CONDITIONS):
        ns = b @ counts[:, j]
        check(ns[0] > 0)
        valid = ns > 0
        size = ns[valid]
        for t, target in enumerate(TARGETS):
            for k, metric in enumerate(CHARGES):
                methods = POLICIES if k < 2 else NAMES
                a = b[valid] @ totals[:, j, t, : len(methods), k]
                check((a > 0).all())
                best = a[:, fixed].min(1)
                rival = {v: a[:, i] for i, v in enumerate(methods)}
                rival["fixed"] = best
                for name, v in rival.items():
                    lo, hi = band(v / size)
                    summaries.append(
                        dict(
                            group=part,
                            target=target,
                            price=metric,
                            method=name,
                            n=size[0],
                            total=v[0],
                            mean=v[0] / size[0],
                            lo=lo,
                            hi=hi,
                            draws=len(size) - 1,
                            seed=SEED,
                        )
                    )
                for key in (WIN, "involved", "mass", "combined"):
                    if key not in methods:
                        continue
                    mine = rival[key]
                    for name, v in rival.items():
                        if name == key:
                            continue
                        if name in PROOF or name == "combined":
                            if key != "combined":
                                continue
                        delta = (v - mine) / size
                        ratio = v / mine
                        lo, hi = band(delta)
                        x, y = band(ratio)
                        out.append(
                            dict(
                                group=part,
                                target=target,
                                price=metric,
                                method=key,
                                versus=name,
                                n=size[0],
                                ours=mine[0],
                                theirs=v[0],
                                gain=delta[0],
                                lo=lo,
                                hi=hi,
                                ratio=ratio[0],
                                ratio_lo=x,
                                ratio_hi=y,
                                doubled=int((ratio[1:] >= 2).sum()),
                                better=int((delta[1:] > 0).sum()),
                                draws=len(size) - 1,
                                seed=SEED,
                            )
                        )
    check(DRAWS == 10000)
    return summaries, out
