"""Attribution by exchanging only one marked passage between two existing editions."""

import math

import numpy as np

from .scope_pair import QUESTIONS, TIMES, check
from .scope_pair_grade import DECISIONS, SUBSETS, active, by_passage, weights
from .scope_size import SIZES

NAMES = ("mass", "centroid", "nearest")
POS = ("original", "exchanged", "background_a", "background_b", "symmetric")
ATTR = ("two_right", "two_wrong", "same_preference", "one_or_more_ties")
HITS = (
    "both_original",
    "both_exchanged",
    "all_four",
    "a_changed",
    "b_changed",
    "both_changed",
    "original_different",
    "exchanged_different",
)
REC = (
    "moved_choices",
    "moved_original",
    "moved_exchanged",
    "moved_a",
    "moved_b",
    "moved_symmetric",
)
EFFECT = ("local_abs", "rest_abs", "local_sq", "rest_sq", "signed")
COUNT = ("supported", *POS, *("tie_" + k for k in POS), *ATTR, *HITS, *REC)
ALL = (*COUNT, *EFFECT)


def signed(values):
    """Integer arithmetic after expressing all eight finite binary64 scores on one lattice."""
    ratio = [float(x).as_integer_ratio() for x in values]
    den = max(b for _, b in ratio)
    raw = [a * (den // b) for a, b in ratio]
    a, b, u, v = (raw[i] - raw[i + 1] for i in range(0, 8, 2))
    original = a - b
    swapped = u - v
    local = (a - u) + (v - b)
    rest = (a - b) + (u - v)
    check(local == original - swapped)

    def flag(x):
        return int(x > 0) - int(x < 0)

    signs = (flag(original), flag(-swapped), flag(a - u), flag(v - b), flag(local))
    correct = original > 0 and swapped < 0
    wrong = original < 0 and swapped > 0
    unchanged = (original > 0 and swapped > 0) or (original < 0 and swapped < 0)
    tie = original == 0 or swapped == 0
    fate = (correct, wrong, unchanged, tie)
    check(
        sum(fate) == 1
        and correct == (local > abs(rest))
        and wrong == (-local > abs(rest))
        and tie == (abs(local) == abs(rest))
    )
    return signs, fate, local / (2 * den), rest / (2 * den)


def one(x, other, y, group, verify=False):
    """Two editions and two worlds in which the source version was exchanged."""
    n = len(y)
    check(x.shape == other.shape == (4, n, 3) and np.isfinite(x).all() and np.isfinite(other).all())
    req = group < 2
    check(np.all(y[req] >= 0) and np.all(y[req, 0] != y[req, 1]))
    expected = y[:, (0, 1, 1, 0)].T
    pred = x.argmax(-1)
    first, second, flip_a, flip_b = pred
    old = (pred[:2] == expected[:2]).all(0)
    new = (pred[2:] == expected[2:]).all(0)
    a = first != flip_a
    b = second != flip_b
    out = dict(
        zip(
            HITS, (old, new, old & new, a, b, a & b, first != second, flip_a != flip_b), strict=True
        )
    )
    out["moved_choices"] = (pred != other.argmax(-1)).sum(0)
    out["supported"] = req
    s = np.zeros((len(POS), n), int)
    r = np.zeros_like(s)
    f = np.zeros((len(ATTR), n), bool)
    e = np.zeros((2, n))
    for j in np.flatnonzero(req):
        labels = y[j]
        v = x[:, j][:, labels].ravel()
        s[:, j], f[:, j], e[0, j], e[1, j] = signed(v)
        w = other[:, j][:, labels].ravel()
        r[:, j] = s[:, j] if np.array_equal(v, w) else signed(w)[0]
        if verify:
            t = [
                math.fsum((v[2 * i], -v[2 * i + 1], -v[2 * k], v[2 * k + 1]))
                for i, k in ((0, 1), (3, 2), (0, 2), (3, 1))
            ]
            t.append(math.fsum((v[0], -v[1], -v[2], v[3], -v[4], v[5], v[6], -v[7])))
            check(np.array_equal(np.sign(t), s[:, j]))
    for j, k in enumerate(POS):
        out[k] = s[j] > 0
        out["tie_" + k] = req & (s[j] == 0)
        out[REC[j + 1]] = s[j] != r[j]
    out.update(zip(ATTR, f, strict=True))
    out.update(zip(EFFECT, (abs(e[0]), abs(e[1]), e[0] ** 2, e[1] ** 2, e[0]), strict=True))
    check(sum(f).sum() == req.sum() and (f[0] <= out["original"]).all())
    return np.stack([out[k] for k in ALL])


def measure(x, owner, y, group, verify):
    check(x.shape == (2, len(NAMES), len(TIMES), len(SIZES), 4, len(y), 4))
    result = np.empty((*x.shape[1:4], len(ALL), len(y)))
    for i, t, j in np.ndindex(*x.shape[1:4]):
        a, b = x[:, i, t, j, :, :, 1:]
        result[i, t, j] = one(a, b, y, group, verify)
    return by_passage(owner, group, dict(totals=result))


def validate(data, base):
    n = data["size"]
    for k in ("passage", "group", "size"):
        check(np.array_equal(data[k], base[k]))
    x = data["totals"]
    check(x.shape == (3, 2, len(SIZES), len(ALL), len(n)) and np.isfinite(x).all())
    check(n.sum() == QUESTIONS and np.unique(data["passage"]).size == 664)
    req = n * (data["group"] < 2)
    for k in COUNT:
        v = x[:, :, :, ALL.index(k)]
        check((v >= 0).all() and (v == v.astype(int)).all())
        cap = req if k not in HITS and k != "moved_choices" else n
        check((v <= (4 if k == "moved_choices" else 1) * cap).all())
    check((sum(x[:, :, :, ALL.index(k)] for k in ATTR) == req).all())
    check(
        np.array_equal(
            x[:, :, :, ALL.index("supported")], np.broadcast_to(req, x.shape[:3] + n.shape)
        )
    )
    for i, b in enumerate((0, -2, -1)):
        for k, r in (
            ("original", "wins"),
            ("tie_original", "ties"),
            ("both_original", "both"),
            ("original_different", "changed"),
        ):
            check(
                np.array_equal(x[i, :, -1, ALL.index(k)], base["counts"][b, :, DECISIONS.index(r)]),
                k,
                r,
                i,
            )
    # Both orientations with no background are the same comparison.
    test = x[:, :, 0]
    for k in ("background_a", "background_b", "symmetric", "exchanged"):
        for prefix in ("", "tie_"):
            check(
                np.array_equal(
                    test[:, :, ALL.index(prefix + "original")], test[:, :, ALL.index(prefix + k)]
                )
            )
    check(not test[:, :, ALL.index("same_preference")].any())
    check((test[:, :, ALL.index("rest_abs")] < 1e-10).all())


def report(data, base):
    validate(data, base)
    scores, limits, comparisons = [], [], []
    w = weights(664)
    for part in SUBSETS:
        keep = active(data["group"], part)
        number = int(data["size"][keep].sum())
        sums = data["totals"][..., keep].sum(-1)
        for i, j, z in np.ndindex(3, 2, len(SIZES)):
            tag = dict(method=NAMES[i], strength=TIMES[j], size=SIZES[z], subset=part, n=number)
            a = dict(zip(ALL, sums[i, j, z], strict=True))
            values = {k: int(a[k]) for k in COUNT}
            need = part in ("binary", "unknown", "required")

            def credit(k, x=a, permit=need, denom=number):
                return 100 * (x[k] + x["tie_" + k] / 2) / denom if permit else ""

            neutral = 50 * a["supported"] / number if need else ""
            avg = 0.5 * (credit("original") + credit("exchanged")) if need else ""
            support = a["supported"]
            effect = {k: (a[k] / support if support else "") for k in EFFECT}
            scores.append(
                dict(
                    **tag,
                    **values,
                    **effect,
                    **{k + "_pct": credit(k) for k in POS},
                    both_orders_pct=avg,
                    neutral_pct=neutral,
                )
            )
        if part not in ("binary", "unknown", "required"):
            continue

        def pool(v, selected=keep):
            tmp = np.zeros((w.shape[1], v.shape[0]))
            np.add.at(tmp, data["passage"][selected], v[:, selected].T)
            return w @ tmp

        denom = pool(data["size"][None])
        check((denom > 0).all())
        for i, j in np.ndindex(3, 2):
            settings = data["totals"][i, j]

            def point(k, v=settings):
                return v[:, ALL.index(k)] + 0.5 * v[:, ALL.index("tie_" + k)]

            avg = 50 * pool(point("original") + point("exchanged")) / denom
            coin = 50 * pool(settings[:, ALL.index("supported")]) / denom
            both = 100 * pool(settings[:, ALL.index("two_right")]) / denom
            for key, vals in (
                ("mean_assignment", avg),
                ("above_neutral", avg - coin),
                ("two_right", both),
            ):
                low, high = np.quantile(vals[1:], (0.025, 0.975), axis=0)
                for k, s in enumerate(SIZES):
                    limits.append(
                        dict(
                            method=NAMES[i],
                            strength=TIMES[j],
                            subset=part,
                            metric=key,
                            size=s,
                            pct=vals[0, k],
                            lo=low[k],
                            hi=high[k],
                        )
                    )
            for test, v in (
                ("full_less_neutral", avg[:, -1] - coin[:, -1]),
                ("full_less_focal", avg[:, -1] - avg[:, 0]),
            ):
                primary = int(TIMES[j] == 1 and part == "required")
                b = 0.025 / 6
                l1, l2, h2, h1 = np.quantile(v[1:], (b, 0.025, 0.975, 1 - b))
                comparisons.append(
                    dict(
                        method=NAMES[i],
                        strength=TIMES[j],
                        subset=part,
                        contrast=test,
                        points=v[0],
                        lo=l2,
                        hi=h2,
                        primary=primary,
                        family_lo=l1 if primary else "",
                        family_hi=h1 if primary else "",
                        draws=len(v) - 1,
                    )
                )
    check(sum(r["primary"] for r in comparisons) == 6)
    return dict(scores=scores, intervals=limits, effects=comparisons)
