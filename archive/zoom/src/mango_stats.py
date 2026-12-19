"""Recompute the queue bill, every depth winner and the mixture in paired draws."""

import numpy as np

from .guten import check
from .mango_grade import QUALITY, ROLES, metrics
from .mango_replay import N_FIXED, REFERENCE

DRAWS = 10000
SEED = 910977


def envelope(values, x):
    """Best query-independent point at each exact mean depth, and up to that cost."""
    n, k = values.shape
    check(x.shape == (n,) and np.all((x >= 0) & (x <= k - 1)))
    best = np.full(n, -np.inf)
    cap = np.full(n, -np.inf)
    flat = np.full(n, -np.inf)
    for i in range(k):
        left = values[:, i]
        flat = np.maximum(flat, np.where(x >= i, left, -np.inf))
        best = np.maximum(best, np.where(x == i, left, -np.inf))
        for j in range(i + 1, k):
            a = (x - i) / (j - i)
            u = left * (1 - a) + values[:, j] * a
            best = np.maximum(best, np.where((x >= i) & (x <= j), u, -np.inf))
    cap = np.maximum(flat, best)
    check(np.isfinite(cap).all() and np.isfinite(best).all())
    return flat, best, cap


def intervals(stage, d, draws=DRAWS):
    sizes = d["limit"]
    n = len(sizes)
    w = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), draws + 1).astype("d")
    w[0] = 1
    counts = w @ sizes
    obs = counts[:, [0, 0, 1, 2]]
    check((counts[:, 0] > 0).all())
    # Zero hard-case draws have no defined hard estimate. Keep and report them.
    prior = d["values"][REFERENCE]
    fixed = d["values"][:N_FIXED]
    table = metrics(d)[0]
    anchor = (w @ prior[:, :4]) / np.where(obs > 0, obs, np.nan)
    depth = []
    for k in range(9):
        x = fixed[table[:N_FIXED, 6] == k, :, 0]
        x = np.unique(x, axis=0)
        check(len(x) > 0)
        depth.append(np.max(w @ x.T, 1) / counts[:, 0])
    panel = np.column_stack(depth)
    rows = []
    for j, (role, i) in enumerate(zip(ROLES, d["selected"], strict=True)):
        a = w @ d["values"][i]
        random = w @ d["random"][j]
        pred = a[:, :4] / np.where(obs > 0, obs, np.nan)
        bill = a[:, 6] / counts[:, 0]
        at_most, mix, cap = envelope(panel, bill)
        pairs = [("fixed", 0, at_most), ("exact_mixture", 0, mix), ("mixture", 0, cap)]
        pairs.extend(("eight", k, anchor[:, k]) for k in range(4))
        pairs.extend(
            ("shuffle", k, random[:, k] / np.where(obs[:, k] > 0, obs[:, k], np.nan))
            for k in range(4)
        )
        for tag, k, rival in pairs:
            mine = pred[:, k]
            diff = 100 * (mine - rival)
            keep = np.isfinite(diff[1:])
            lo, hi = np.quantile(diff[1:][keep], [0.025, 0.975])
            rows.append(
                dict(
                    stage=stage,
                    role=role,
                    index=int(i),
                    against=tag,
                    metric=QUALITY[k],
                    n=int(obs[0, k]),
                    articles=n,
                    bill=bill[0],
                    mine=100 * mine[0],
                    rival=100 * rival[0],
                    delta=diff[0],
                    lo=lo,
                    hi=hi,
                    draws=draws,
                    defined=int(keep.sum()),
                    seed=SEED,
                )
            )
    return rows
