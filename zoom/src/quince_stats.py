"""Reprice fixed competitors and their mixtures on every paired article draw."""

import numpy as np

from .guten import check
from .mango_grade import QUALITY, ROLES
from .mango_replay import REFERENCE
from .mango_stats import DRAWS, SEED, envelope


def matrix(limit, x, draws=DRAWS):
    n = len(limit)
    w = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), draws + 1).astype("d")
    w[0] = 1
    count = w @ limit
    size = count[:, 0]
    panel = []
    depth = x[:, 0, 6] / limit[0, 0]
    for k in range(9):
        z = x[depth == k, :, 0]
        u = np.unique(z, axis=0)
        check(len(u) > 0)
        best = np.zeros(len(w))
        for begin in range(0, len(u), 128):
            best = np.maximum(best, (w @ u[begin : begin + 128].T).max(1))
        panel.append(best / size)
    return w, count[:, [0, 0, 1, 2]], np.column_stack(panel)


def compare(stage, role, i, w, obs, panel, anchor, actual, shuffled):
    n = obs[:, 0]
    div = np.where(obs > 0, obs, np.nan)
    a = w @ actual
    b = w @ shuffled
    q = a[:, :4] / div
    work = a[:, 6] / n
    flat, exact, mix = envelope(panel, work)
    values = [("fixed", 0, flat), ("exact_mixture", 0, exact), ("mixture", 0, mix)]
    for name, y in (("shuffle", b[:, :4] / div), ("eight", (w @ anchor[:, :4]) / div)):
        values.extend((name, k, y[:, k]) for k in range(4))
    out = []
    for label, k, u in values:
        delta = 100 * (q[:, k] - u)
        valid = delta[1:][np.isfinite(delta[1:])]
        lo, hi = np.quantile(valid, [0.025, 0.975])
        out.append(
            dict(
                stage=stage,
                role=role,
                index=int(i),
                against=label,
                metric=QUALITY[k],
                n=int(obs[0, k]),
                articles=w.shape[1],
                bill=work[0],
                mine=100 * q[0, k],
                rival=100 * u[0],
                delta=delta[0],
                lo=lo,
                hi=hi,
                draws=len(w) - 1,
                defined=len(valid),
                seed=SEED,
            )
        )
    return out


def earlier(stage, d, x, draws=DRAWS):
    w, c, p = matrix(d["limit"], x, draws)
    out = []
    for j, (role, i) in enumerate(zip(ROLES, d["selected"], strict=True)):
        out += compare(stage, role, i, w, c, p, x[REFERENCE], d["values"][i], d["random"][j])
    return out
