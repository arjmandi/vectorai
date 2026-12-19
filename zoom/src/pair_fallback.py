"""Preserve the historical routing decisions. Enumerate fixed cheap comparisons exactly."""

from fractions import Fraction

import numpy as np

from .pair_release import OUT, require

PLAN = OUT / "pair_fallback_choices.npz"
PANEL = OUT / "pair_fallback_labels.npz"
GROUPS = ("test", "musique")
BOOK = ("gate", "gap", "first", "second", "equal")
ALLOW = (5, 10, 25, 50, 100)
POLICY = tuple(f"{f}_{a}{k}" for f in BOOK for a in ALLOW for k in ("", "_safe"))
N = {"test": 7405, "musique": 1252}


def events(s, t):
    """Emit (nonnegative knot, right-limit winner). First item wins at zero.

    Inputs are the exact stored binary values. Earlier items have larger or
    equal intercepts. At a positive knot any line winning on the left has
    at least the intercept of a line taking over, so an input-order tie is
    already represented on the left. At zero keep the first item explicitly.
    """
    s = list(map(lambda x: Fraction(float(x)), s))
    t = list(map(lambda x: Fraction(float(x)), t))
    require(len(s) == len(t) and 1 <= len(s) <= 4 and s == sorted(s, reverse=True))
    knots = {
        (s[i] - s[j]) / (t[j] - t[i])
        for i in range(len(s))
        for j in range(i + 1, len(s))
        if t[j] > t[i]
    }
    ids = range(len(s))
    current = 0
    for v in sorted(knots):
        now = [a + v * b for a, b in zip(s, t, strict=True)]
        require(max(ids, key=now.__getitem__) == current)
        best = max(ids, key=lambda i: (now[i], t[i]))
        if best != current:
            require(t[best] > t[current])
            yield v, best
            current = best
    require(current == max(ids, key=t.__getitem__))


def knots(s, t, width, reverse=False):
    require(s.shape == t.shape == (len(width), 4))
    items = range(len(width))
    points = []
    for i in reversed(items) if reverse else items:
        n = width[i]
        points.extend((v, i, j) for v, j in events(s[i, :n], t[i, :n]))
    points.sort()
    rows = []
    markers = []
    active = np.zeros(len(width), "u1")
    at_one = np.zeros(len(width), "u1")
    prior = None
    for v, i, j in points:
        if prior != v:
            markers.append(str(v))
        group = len(markers) - 1
        rows.append((group, i, int(active[i]), j))
        active[i] = j
        if v < 1:
            at_one[i] = j
        prior = v
    valid = np.arange(4)[None, :] < width[:, None]
    pure = np.where(valid, t, -np.inf).argmax(1)
    require(np.array_equal(pure, active))
    return dict(
        knots=np.array(markers, dtype=str),
        events=np.array(rows, "i").reshape(-1, 4),
        at_one=at_one,
        pure=active,
    )


def walk(threshold, first, second, width):
    """Classify forced, lexical, scored and deferred requests, in that order."""
    taken = np.zeros(len(width), "u1")
    stage = np.where(width == 1, 0, 3).astype("u1")
    for n, (index, risk) in enumerate((first, second), 1):
        keep = (stage == 3) & (risk < threshold)
        taken[keep] = index[keep]
        stage[keep] = n
    require((taken < width).all())
    return stage, taken


def read(group, d, keys):
    return [d[group + "_" + k] for k in keys.split()]


def check_plan(d):
    require(tuple(d["policy"]) == POLICY)
    for k in GROUPS:
        w, p, route, steps, unit, one, pure = read(
            k, d, "width pick stage events knots at_one pure"
        )
        require(w.shape == (N[k],) and (1 <= w).all() and (w <= 4).all())
        require(p.shape == route.shape == (len(POLICY), N[k]))
        require((p < w).all() and (p[route == 1] == 0).all() and (p[route == 3] == 0).all())
        require(np.array_equal(route == 0, np.broadcast_to(w == 1, p.shape)) and (route <= 3).all())
        require(
            steps.shape[1] == 4 and np.array_equal(np.unique(steps[:, 0]), np.arange(len(unit)))
        )
        require(np.all(np.diff(steps[:, 0]) >= 0))
        v = list(map(Fraction, unit))
        require(v == sorted(set(v)) and v[0] >= 0)
        flag = np.zeros_like(w)
        point = np.zeros_like(w)
        for group, i, prev, j in steps:
            require(prev == flag[i] and prev < j < w[i])
            flag[i] = j
            if v[group] < 1:
                point[i] = j
        require(np.array_equal(flag, pure) and np.array_equal(point, one))


def save(file, arrays, action):
    require(action in ("export", "verify"))
    require(all(v.dtype.kind in "Uibfu" for v in arrays.values()))
    if action == "export" and not file.exists():
        with file.open("xb") as f:
            np.savez_compressed(f, **arrays)
    with np.load(file, allow_pickle=False) as z:
        require(set(z.files) == set(arrays))
        for k, v in arrays.items():
            w = z[k]
            require(v.dtype == w.dtype and np.array_equal(w, v), k)
