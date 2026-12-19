"""Reproducible whole-page-cluster uncertainty, with anonymous cluster rows."""

import numpy as np

from .caraway_rank import NAMES
from .guten import check

DEPTHS = (1, 4, 8, 16)
CONTROL = NAMES + ("interleaved",)
SIGNALS = ("long", "text")
SEED = 801942
DRAWS = 10000


def group_ids(rows):
    table = {}
    return np.array([table.setdefault(k, len(table)) for k in rows], dtype="i")


def aggregate(group, values):
    check(
        len(group) == len(values)
        and len(group) > 0
        and min(group) == 0
        and len(set(group)) == max(group) + 1
    )
    output = np.zeros((max(group) + 1, *values.shape[1:]), dtype="i")
    np.add.at(output, group, values)
    return output


def ordered(counts):
    # Sort by outcome pattern, discarding keys and source order before publication.
    rows = counts.reshape(len(counts), -1)
    return rows[np.lexsort(rows[:, ::-1].T)]


def anonymize(labels, hits, n):
    check(hits.shape == (len(labels), len(CONTROL), 2, 4) and n.shape == (len(labels), 3))
    check((hits <= n[:, None, 1:, None]).all())
    merged = aggregate(group_ids(labels), np.column_stack([n, hits.reshape(len(labels), -1)]))
    rows = ordered(merged)
    check(rows.max() < 32768)
    return rows.astype("i2")


def cluster_boot(values, denom, seed=SEED, draws=DRAWS):
    """Ratio of resampled sums. Never macro-average article percentages."""
    n = len(denom)
    check(len(values) == n and (denom >= 1).all() and n > 0)
    x = np.ascontiguousarray(values, dtype="d").reshape(n, -1)
    out = np.empty((draws, x.shape[1]), "d")
    rng = np.random.default_rng(seed)
    for begin in range(0, draws, 128):
        b = min(draws - begin, 128)
        ix = rng.integers(0, n, (b, n))
        freq = np.array([np.bincount(r, minlength=n) for r in ix], dtype="d")
        out[begin : begin + b] = freq @ x / (freq @ denom)[:, None]
    return out.reshape(draws, *values.shape[1:])


def ci(arr, count):
    tail = 0.025 / count
    a, b, c, d = np.quantile(arr, [tail, 0.025, 0.975, 1 - tail])
    return dict(lo=float(b), hi=float(c), sim_lo=float(a), sim_hi=float(d))


def rank_tables(part, data):
    sizes = data[:, 0]
    n = int(sizes.sum())
    counts = data[:, 3:].reshape(-1, len(CONTROL), 2, 4)
    check(
        (counts >= 0).all()
        and (counts <= data[:, None, 1:3, None]).all()
        and (np.diff(counts, axis=3) >= 0).all()
    )
    values = counts.sum(0)
    totals = data[:, 1:3].sum(0)
    table = []
    paired = []
    draws = cluster_boot(counts, sizes)
    mine = CONTROL.index("transport")
    for j, key in enumerate(SIGNALS):
        for k, depth in enumerate(DEPTHS):
            for i, tag in enumerate(CONTROL):
                table.append(
                    dict(
                        part=part,
                        metric=key,
                        depth=depth,
                        name=tag,
                        n=n,
                        eligible=int(totals[j]),
                        success=int(values[i, j, k]),
                        pct=100 * values[i, j, k] / n,
                        recall=100 * values[i, j, k] / max(totals[j], 1),
                    )
                )
            for menu in ("direct", "all"):
                ids = [
                    i
                    for i, t in enumerate(CONTROL)
                    if i != mine and (menu == "all" or not ("transport" in t or "all_fusion" in t))
                ]
                best = ids[int(np.argmax(values[ids, j, k]))]
                delta = 100 * (draws[:, mine, j, k] - draws[:, ids, j, k].max(1))
                paired.append(
                    dict(
                        part=part,
                        metric=key,
                        depth=depth,
                        against=menu,
                        leader=CONTROL[best],
                        n=n,
                        eligible=int(totals[j]),
                        clusters=len(data),
                        mine=100 * values[mine, j, k] / n,
                        rival=100 * values[best, j, k] / n,
                        delta=100 * (values[mine, j, k] - values[best, j, k]) / n,
                        **ci(delta, 8),
                        draws=DRAWS,
                        seed=SEED,
                    )
                )
    return table, paired
