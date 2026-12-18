"""Features available without generating any answer. Coordinates are absolute book words."""

import numpy as np

from experiments.common import tokens

from .azalea_display import ESTIMATES as A
from .azalea_display import atoms
from .freesia import parts
from .guten import WIDTHS, check
from .guten_windows import QUANTUM
from .magnolia_display import ESTIMATES as M
from .magnolia_display import RAW
from .poppy_features import QTYPE, base_row
from .poppy_field import coordinates, dice

AZ = tuple(k for k in A if k == "prior" or k.endswith("_100_0"))
MA = tuple(k for k in M if k.endswith("_100_0") or k in RAW)
FORECASTS = tuple("azalea." + k for k in AZ) + tuple("magnolia." + k for k in MA)
OBSERVABLE = (
    "width",
    "length",
    "fraction",
    "pieces",
    "gaps",
    "smallest",
    "longest",
    "gap_sum",
    "max_gap",
    "input",
    "source_types",
    "question",
    "question_types",
    "question_recall",
    "question_density",
    "cues",
    "q_polarity",
    "ending",
    "repeated_source",
) + tuple("asks_" + k for k in QTYPE)
KERNELS = ("positions", "vocabulary", "interval")
FIELDS = ("contains", "left", "center", "right", "fraction", "second", "maximum")


def laws(earlier, latest, i):
    a = [atoms(earlier, i, k) for k in AZ]
    b = [atoms(latest[k][0], i, latest[k][1]) for k in MA]
    return a + b


def joint(components):
    spans, raw = zip(*components, strict=True)
    loc, ix = np.unique(np.vstack(spans), axis=0, return_inverse=True)
    mass = np.zeros((len(loc), len(components)), dtype="i8")
    np.add.at(
        mass,
        (ix.ravel(), np.repeat(np.arange(len(components)), list(map(len, raw)))),
        np.concatenate(raw),
    )
    keep = mass.sum(1) > 0
    check((mass >= 0).all() and keep.any())
    check((mass.sum(0) == np.array([np.sum(q) for q in raw])).all())
    return loc[keep], mass[keep]


def reveal(displays, spans):
    """Measure exposed atoms from the prefix length of each union of intervals."""
    a, b = spans.T
    check(((a >= 0) & (b > a)).all())
    mid = (a + b - 1) // 2
    probes = np.column_stack([a, mid, b - 1, b])
    cols, inv = np.unique(probes.ravel(), return_inverse=True)
    inv = inv.reshape(probes.shape)
    starts = []
    stops = []
    row = []
    for i, parts_ in enumerate(displays):
        end = -1
        for x, y in parts_:
            check(0 <= x < y and end < x)
            end = y
            row.append(i)
            starts.append(x)
            stops.append(y)
    # Number of active pieces at each queried word, plus the total number of exposed
    # positions strictly to the left of it. Interpolate exactly between endpoints.
    points = np.unique(np.concatenate([cols, np.asarray(starts, "i8"), np.asarray(stops, "i8")]))
    ids = np.searchsorted(points, cols)
    delta = np.zeros((len(displays), len(points)), "i")
    if row:
        np.add.at(delta, (row, np.searchsorted(points, starts)), 1)
        np.add.at(delta, (row, np.searchsorted(points, stops)), -1)
    active = delta.cumsum(1)
    check(((active == 0) | (active == 1)).all() and not active[:, -1].any())
    measures = np.cumsum(active[:, :-1] * np.diff(points), axis=1)
    prefix = np.pad(measures, ((0, 0), (1, 0)))[:, ids]
    hit = prefix[:, inv[:, 3]] - prefix[:, inv[:, 0]]
    bits = active[:, ids]
    return hit, tuple(bits[:, inv[:, j]] for j in range(3))


def gram(a):
    s = np.sqrt(np.maximum(np.diag(a), 0))
    denom = s[:, None] * s[None, :]
    return np.divide(a, denom, out=np.zeros_like(a, dtype="d"), where=denom > 0)


def coverage(displays, components):
    spans, w = joint(components)
    size = spans[:, 1] - spans[:, 0]
    count, (left, center, right) = reveal(displays, spans)
    check((count >= 0).all() and (count <= size).all())
    y = count / size
    whole = count == size
    p = w / w.sum(0)
    # A duplicate proposal at exactly the same interval contributes its combined mass.
    full = whole.astype("d")
    exact = np.rint(full @ w).astype("i8")
    hits = np.stack(
        [
            full @ p,
            left @ p,
            center @ p,
            right @ p,
            y @ p,
            (y * y) @ p,
            np.column_stack([np.max(whole * v, axis=1) for v in p.T]),
        ],
        axis=2,
    )
    check(((hits >= 0) & (hits <= 1 + 1e-10)).all())
    check(np.allclose(exact / w.sum(0), hits[:, :, 0]))
    square = gram((full * p.mean(1)) @ full.T)
    return exact, hits, square


def source(q, shelf, g, io, policies, signals, gain):
    check(len(signals) == len(FORECASTS) == 14)
    allsets = tuple(s for level in g.levels for s in level)
    exact, obs, k = coverage(allsets, signals)
    ptr = np.r_[0, np.cumsum(g.widths)]
    check(g.index.shape == gain.shape == (len(policies), 3))
    verified = 0
    for j, key in enumerate(policies):
        root = key.split("__", 1)[0]
        if root in FORECASTS:
            check(np.array_equal(exact[ptr[:-1] + g.index[j], FORECASTS.index(root)], gain[j]))
            verified += 1
    check(verified == 5 * len(FORECASTS))
    check((np.abs(sum(w.sum() for _, w in signals) - QUANTUM * len(signals))) < 4000)
    text = tokens(q)
    qset = set(text)
    rows = []
    types = []
    e, f = g.edges
    deg = [(np.zeros(len(e)), e.sum(1)), (e.sum(0), f.sum(1)), (f.sum(0), np.zeros(f.shape[1]))]
    for h, group in enumerate(g.levels):
        counts = np.bincount(g.index[:, h], minlength=len(group))
        for i, r in enumerate(group):
            words = parts(shelf, r, WIDTHS[h])
            base, bag = base_row(text, qset, (), h, "", words, r, (io[ptr[h] + i], 0))
            entry = {key: base[key] for key in OBSERVABLE}
            types.append(bag)
            entry["degree_left"] = deg[h][0][i]
            entry["degree_right"] = deg[h][1][i]
            entry["population"] = len(group)
            entry["votes"] = counts[i]
            rows.append(tuple(entry.values()))
    names = list(entry)
    x = [np.asarray(rows, "d")]
    for h, form in enumerate(FORECASTS):
        names.extend(form + "." + j for j in FIELDS)
        x.append(obs[:, h])
    levels = np.repeat(np.arange(3), g.widths)
    loc = np.arange(len(allsets))
    proposals = (loc[:, None] == (ptr[:-1] + g.index).T[levels]).astype("d")
    check(np.all(proposals.sum(1) > 0))
    for title, block in (("hit", obs[:, :, 0]), ("overlap", obs[:, :, 4])):
        best = np.maximum.reduceat(block, ptr[:-1], axis=0)[levels]
        delta = best - block
        names.extend(title + ".gap." + name for name in FORECASTS)
        x.append(delta)
        names.extend(title + "." + key for key in ("mean", "std", "min", "max", "supporters"))
        x.append(
            np.column_stack(
                [block.mean(1), block.std(1), block.min(1), block.max(1), (delta <= 1e-9).sum(1)]
            )
        )
    x.append(proposals)
    names.extend("from." + key for key in policies)
    kernels = np.stack([coordinates(allsets), dice(types), k])
    check(np.isfinite(kernels).all() and kernels.min() >= -1e-10 and kernels.max() <= 1 + 1e-10)
    check(np.allclose(kernels, kernels.transpose(0, 2, 1)))
    mineig = float(np.linalg.eigvalsh(kernels).min())
    check(mineig >= -1e-8)
    value = np.column_stack(x).astype("f")
    check(
        value.shape == (len(allsets), len(names))
        and np.isfinite(value).all()
        and len(set(names)) == len(names)
    )
    return tuple(names), value, kernels.astype("f"), mineig, verified * 3
