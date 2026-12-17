"""Each position can transmit at the first layer for which its update is skipped."""

import numpy as np

from .aspen import WIDTH, multiply
from .pine import Layout, allocate, diffuse, sequence, visible
from .rowan import check

RATES = (0.125, 0.25, 0.3125, 0.375, 0.4375, 0.5)
CHECK = (0.25, 0.375)
MODES = ("omit", "first", "seventh", "both")
EXTRA = ("matched", "uniform", "raw")
FULL = ("full", 1.0, "omit")
PRIMARY = ("adapted", "heat", 0.25, "both")


def options():
    yield FULL
    for rate in RATES:
        for mode in MODES:
            yield "heat", rate, mode
        if rate in CHECK:
            for sel in EXTRA:
                for mode in ("omit", "both"):
                    yield sel, rate, mode


MENU = tuple(options())


def choose_count(forecast, n, method, width):
    """Use the earlier allocation at any specified count, including intermediate widths."""
    mask = visible(n)
    v = np.asarray(forecast, dtype=float)
    check(
        method in ("heat", *EXTRA)
        and v.shape == (*mask.shape, 5)
        and np.isfinite(v).all()
        and (v >= 0).all()
        and (np.abs(v.sum(1) - 1) < 0.002).all()
        and not v[~mask].any()
    )
    check(
        width.shape == n.shape
        and width.dtype.kind in "iu"
        and (width > 0).all()
        and (width <= n).all()
    )
    p = v[:, :, :2].mean(2)
    g, late, a = v[:, :, 2], v[:, :, 3], v[:, :, 4]
    if method == "uniform":
        return sequence(0.55 * p + 0.45 * g, mask, width, width)
    if method != "raw":
        g = 0.5 * (g + diffuse(g, mask))
        late = 0.5 * (late + diffuse(late, mask))
    z = allocate(p, g, late, mask, width, False)
    if method == "matched":
        z = sequence(0.55 * p + 0.45 * a, mask, (z >= 1).sum(1), (z == 2).sum(1))
    check(np.array_equal(z.sum(1), 2 * width) and not z[~mask].any())
    return z


def layout(pack, forecast, method, rate):
    if method == "full":
        check(rate == 1)
        chosen = 2 * visible(pack.length).astype("i1")
    else:
        check(0 < rate <= 1)
        chosen = choose_count(
            forecast, pack.length, method, np.ceil(pack.length * rate).astype(int)
        )
    return Layout.make(pack, chosen)


def cuts(mode, method):
    check(mode in MODES)
    return mode in ("first", "both"), mode in ("seventh", "both") and method != "uniform"


def inputs(pack, path, mode, method):
    first, seventh = cuts(mode, method)
    # A None in the validity position signals the ordinary shorter input.
    ids, types, pos, valid, gather, end = path.inputs()
    if first:
        ids, types, all_valid = pack.ids, pack.types, pack.valid
    else:
        all_valid = None
    return (ids, types, pos, valid, gather, end, all_valid), seventh


def fees(pack, path, mode, method):
    initial, half = cuts(mode, method)
    n, m = pack.ids.shape
    x = path.first.sum(1, dtype=np.int64)
    y = path.final.sum(1, dtype=np.int64)
    check(((0 < y) & (y <= x) & (x <= pack.bill)).all())
    if method == "uniform":
        check(np.array_equal(x, y))
    out = {}
    for prefix, w, h, k in (
        ("", pack.bill.astype(np.int64), x, y),
        (
            "padded_",
            *(np.full(n, z, dtype=np.int64) for z in (m, path.first.shape[1], path.final.shape[1])),
        ),
    ):
        extra0 = (w - h) * int(initial)
        extra6 = (h - k) * int(half)
        delta = extra0 + extra6
        pairs = 6 * (h * h + k * k) + h * extra0 + k * extra6
        updates = 6 * (h + k)
        total = multiply(updates, pairs, k) + 2 * WIDTH * WIDTH * delta
        full = multiply(12 * w, 12 * w * w, w)
        check((delta >= 0).all() and (total <= full).all())
        out.update(
            {
                prefix + key: v
                for key, v in dict(
                    layers=updates, extra=delta, pairs=pairs, mac=total, full=full
                ).items()
            }
        )
    return out
