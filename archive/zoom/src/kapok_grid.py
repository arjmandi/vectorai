"""Reference-only effects of changing screen-start resolution at fixed source addresses."""

import numpy as np

from .caraway_stats import DRAWS, SEED, aggregate, ci, cluster_boot, group_ids, ordered
from .guten import WIDTHS, check
from .kapok_response import starts

STEPS = tuple(2**j for j in range(11))
METRICS = ("origin", "uniform")
SPLITS = ("all", "required_lists")
SCALE = STEPS[-1]


def masks(x, y):
    """Union of all admissible start residues. Negative starts near word zero are allowed."""
    bit = 0
    for a, z in zip(x, y, strict=True):
        left = int(a) % SCALE
        n = int(z - a)
        check(0 <= n <= max(WIDTHS))
        v = ((1 << n) - 1) << left
        bit |= (v & (2**SCALE - 1)) | (v >> SCALE)
    row = []
    for h in reversed(STEPS):
        bit = (bit & ((1 << h) - 1)) | (bit >> h)
        row.append([SCALE * int(bit & 1), (SCALE // h) * bit.bit_count()])
    return np.asarray(row[::-1], dtype="i")


def place(outer, cost, verify=False):
    """The first row at each scale is exact for zero origin. The second integrates offset."""
    d = np.zeros((len(STEPS), 2, len(WIDTHS)), "i")
    fits = np.zeros(len(WIDTHS), "i")
    if len(outer):
        x, y = starts(outer, 1)
        for k, w in enumerate(WIDTHS):
            fits[k] = int(cost.min() <= w)
            d[:, :, k] = masks(x[:, k], y[:, k])
            if verify:
                left = {s for a, b in outer for s in range(int(b) - w, int(a) + 1)}
                for j, h in enumerate(STEPS):
                    ids = {s % h for s in left}
                    check(
                        d[j, 0, k] == (0 in ids) * SCALE and d[j, 1, k] == len(ids) * (SCALE // h)
                    )
    check((d >= 0).all() and (d <= fits * SCALE).all() and (d[:-1] >= d[1:]).all())
    check((d[:, :, 1:] >= d[:, :, :-1]).all() and (d[0, 0] == d[0, 1]).all())
    return fits, d


def package(rows, panels):
    titles, flags, multi, fits, counts = zip(*rows, strict=True)
    flags = np.asarray(flags, bool)
    required = np.asarray(multi, "i")
    y = np.column_stack([np.stack(fits) * SCALE, np.stack(counts).reshape(len(titles), -1)])
    out = np.column_stack([np.ones(len(titles), "i"), required, y, y * required[:, None]])
    d = dict(steps=np.asarray(STEPS), widths=np.asarray(WIDTHS), metrics=np.asarray(METRICS))
    for k, j in zip(panels, (np.ones(len(titles), bool), flags, ~flags), strict=False):
        result = ordered(aggregate(group_ids(np.asarray(titles)[j]), out[j]))
        check(np.array_equal(result.sum(0), out[j].sum(0)))
        d[k] = result
    return d


def report(key, d, draws=DRAWS):
    n = d[:, 0]
    c = d[:, 2:].reshape(len(n), 2, -1, len(WIDTHS))
    three = c[:, :, 0, :]
    mesh = c[:, :, 1:, :].reshape(len(n), 2, len(STEPS), len(METRICS), len(WIDTHS))
    unit = mesh[:, :, 0, 0]
    delta = np.concatenate(
        [(three - unit)[:, :, None, :], (unit[:, :, None, None] - mesh).reshape(len(n), 2, -1, 3)],
        axis=2,
    )
    check((delta >= 0).all())
    sim = cluster_boot(delta, n, draws=draws) * (100 / SCALE)
    seq = [(0, "three_runs")] + [(w, m) for w in STEPS for m in METRICS]
    for j, name in enumerate(SPLITS):
        for i, (h, m) in enumerate(seq):
            for k, w in enumerate(WIDTHS):
                a = unit[:, j, k].sum() / SCALE
                gain = delta[:, j, i, k].sum() / SCALE
                yield dict(
                    part=key,
                    subset=name,
                    width=w,
                    step=h,
                    layout=m,
                    groups=len(n),
                    n=int(n.sum()),
                    multi=int(d[:, 1].sum()),
                    eligible=int(d[:, j].sum()),
                    unit=float(a),
                    count=float(a + gain if h == 0 else a - gain),
                    gap=float(gain),
                    points=float(100 * gain / n.sum()),
                    draws=draws,
                    seed=SEED,
                    **ci(sim[:, j, i, k], len(WIDTHS)),
                )
