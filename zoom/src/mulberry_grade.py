"""Reference-only checks for exact physical answers, including unmerged adjacent spans."""

import numpy as np

from .caraway_scope import Scope
from .caraway_stats import DRAWS, aggregate, group_ids
from .chervil import original_spans
from .ginkgo import LIMITS, price
from .ginkgo_stats import SIZE, sufficient
from .guten import WIDTHS, check
from .mulberry import FAMILIES, PIECES
from .saffron_stats import rows
from .tarragon_stats import PANELS

SETS = tuple((limit, n) for limit in PIECES for n in FAMILIES)
KEYS = tuple(f"set_{limit}_{n}" for limit, n in SETS)
MAIN = SETS.index((30, 6))
POINTER = "pointer_six"
CROP = "crop_16"
BASES = ("direct", "matched", "prior", "crop", "wide")
OTHERS = ("prior", "crop", "wide")
EXTRA = ("multi", "multi_supported", "multi_shown", "multi_prior", "multi_crop")


def address(ids, key):
    if not key:
        return ()
    s = np.searchsorted(ids, np.asarray(key, "i8"))
    if np.any(s[:, 0] >= s[:, 1]) or np.any(s[1:, 0] < s[:-1, 1]):
        return ()
    unit = tuple((int(a), int(b)) for a, b in s)
    return unit if original_spans(ids, unit) == key else ()


def exact(page, bits, keys):
    """Minimum legal display for any single accepted complete answer."""
    guard = Scope.make(bits, "wide")
    out = np.zeros((len(SETS), 4), bool)
    for key in keys:
        v = address(page.ids, key)
        if not v or len(v) > max(FAMILIES):
            continue
        prices = np.asarray(WIDTHS) >= price(v, guard)
        for limit in PIECES:
            if page.witness(v, limit):
                for n in FAMILIES:
                    if len(v) <= n:
                        j = SETS.index((limit, n))
                        out[j, :3] |= prices
                        out[j, 3] = True
    check((out[4:] >= out[:4]).all() and (out[:, 1:] >= out[:, :-1]).all())
    check((np.diff(out.astype(int).reshape(2, 4, 4), axis=1) >= 0).all())
    return out


def old_inputs(d, x):
    base, extra = sufficient(d, x)
    v = np.concatenate([d["hits"], x["costs"], base], axis=1)
    return np.column_stack([x["head"], extra.reshape(len(v), -1), v.reshape(len(v), -1)]).astype(
        "i1"
    )


def group(part, d, x, multi, units, old):
    """Publish only new counts, aligned to exactly the earlier anonymous title rows."""
    check(all(np.array_equal(d[k], x[k]) for k in ("head", "groups", "flags")))
    check(np.array_equal(old["names"][: len(d["names"])], d["names"]))
    check(all(np.array_equal(old[k], d[k]) for k in ("direct", "matched")))
    a = old_inputs(d, x)
    n = len(a)
    out = dict(designs=np.array(KEYS))
    flags = x["flags"]
    gold = x["head"][:, 3].astype(bool)
    eligible = x["costs"][:, LIMITS.index(CROP)].astype(bool)
    pointers = x["costs"][:, LIMITS.index(POINTER)].astype(bool)
    check(units.shape == (n, len(SETS), 4) and multi.shape == (n,))
    check(
        (units[:, :, :3] <= eligible[:, None, :]).all() and (units[:, :, 3] <= gold[:, None]).all()
    )
    check((multi <= gold).all())
    main = units[:, MAIN, :3]
    for k, j in zip(PANELS[part], (np.ones(n, bool), flags, ~flags), strict=False):
        g = group_ids(d["groups"][j])
        original = aggregate(g, a[j])
        idx = np.lexsort(original[:, ::-1].T)
        check(np.array_equal(old[k], original[idx]))
        # Realized leaders are fixed *only* for the descriptive crossings.
        crosses = []
        for mask in (d["direct"], d["matched"] & d["direct"]):
            select = np.flatnonzero(mask)
            winner = select[d["hits"][j][:, select, :].sum(0).argmax(0)]
            crosses.append(d["hits"][j][:, winner, np.arange(3)].astype(bool))
        crosses.extend(
            [pointers[j], eligible[j], x["costs"][j, LIMITS.index("text_wide")].astype(bool)]
        )
        controls = np.stack(crosses, axis=1)
        z = np.stack([main[j, None, :] & ~controls, ~main[j, None, :] & controls], axis=-1)
        mm = multi[j, None]
        new = np.column_stack(
            [
                units[j].reshape(len(g), -1),
                mm,
                mm & units[j, MAIN, 3, None],
                mm & main[j],
                mm & pointers[j],
                mm & eligible[j],
                z.reshape(len(g), -1),
            ]
        )
        count = aggregate(g, new)
        check(np.all((count >= 0) & (count <= original[:, :1])) and count.max() < 32768)
        out[k] = count[idx].astype("i2")
    return out


def describe(k, old, f, draws=DRAWS):
    check(tuple(f["designs"]) == KEYS)
    y = f[k]
    names = old["names"]
    a = old[k]
    check(len(a) == len(y) and (y >= 0).all() and np.all(y <= a[:, :1]))
    cnt = a[:, 0].astype(int)
    n = int(cnt.sum())
    z = 4 * len(SETS)
    units = y[:, :z].reshape(len(a), len(SETS), 4)
    h = a[:, :4].sum(0)
    multi, available, *other = y[:, z : z + 11].sum(0).tolist()
    others = np.asarray(other).reshape(3, 3)
    cross = y[:, z + 11 :].sum(0).reshape(len(BASES), 3, 2)
    x = a[:, SIZE:].reshape(len(a), -1, 3)
    idx = {s: list(names).index("probe_" + s) for s in (POINTER, CROP, "text_wide")}
    direct = old["direct"]
    controls = dict(
        direct=np.flatnonzero(direct),
        matched=np.flatnonzero(old["matched"] & direct),
        prior=[idx[POINTER]],
        crop=[idx[CROP]],
        wide=[idx["text_wide"]],
    )
    check(
        tuple(controls) == BASES
        and (len(controls["direct"]), len(controls["matched"])) == (1306, 856)
    )
    cap = units.sum(0)
    scores = x.sum(0)
    summary = []
    changes = []
    for j, w in enumerate(WIDTHS):
        ident = dict(part=k, width=w, n=n, titles=len(cnt), text=int(h[3]))
        summary.append(
            dict(
                **ident,
                multi=multi,
                multi_supported=available,
                multi_shown=int(others[0, j]),
                multi_prior=int(others[1, j]),
                multi_crop=int(others[2, j]),
                **{name: int(cap[u, j]) for u, name in enumerate(KEYS)},
                **{"all_" + name: int(cap[u, 3]) for u, name in enumerate(KEYS)},
            )
        )
        for t, (key, group) in enumerate(controls.items()):
            winner = group[scores[group, j].argmax()]
            won, lost = map(int, cross[t, j])
            possible = int(cap[MAIN, j])
            rival = int(scores[winner, j])
            check(won - lost == possible - rival and possible >= won and rival >= lost)
            changes.append(
                dict(
                    **ident,
                    against=key,
                    leader=names[winner],
                    possible=possible,
                    rival=rival,
                    lost=lost,
                    won=won,
                    margin=won - lost,
                    common=possible - won,
                    needed=lost + 1,
                    pct_to_exceed=100 * (rival + 1) / possible if possible else -1,
                )
            )
    v = np.concatenate([x, units[:, :, :3]], axis=1)
    keys = list(names) + list(KEYS)
    which = {t: len(names) + i for i, t in enumerate(KEYS)}
    paired = rows(k, cnt, keys, draws, v, which, controls, "recoverable")
    return summary, changes, paired
