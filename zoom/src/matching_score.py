"""Audit fixed-policy mixtures on a common denominator. No use of private checkpoints."""

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .matching_read import CONTROLS, PROBES, compare_archive
from .matching_release import check
from .rays_score import resample

MIXES = (0.0, 0.005, 0.01, 0.025, 0.05, 0.1, 0.15, 0.1668, 0.18, 0.2, 0.25, 0.5, 1.0)


@dataclass(frozen=True)
class BookPanel:
    methods: tuple
    totals: np.ndarray
    mass: np.ndarray
    owner: np.ndarray
    lengths: np.ndarray


def joined(old, more):
    check(tuple(more["strength"]) == PROBES)
    check(all(np.array_equal(old[k], more[k]) for k in ("owner", "lengths")))
    compare_archive(more, old)
    names = tuple(map(str, old["methods"]))
    extra = tuple(map(str, more["methods"]))
    check((set(names) & set(extra)) == set(CONTROLS))
    j = [list(old["strength"]).index(t) for t in PROBES]
    a = [i for i, k in enumerate(extra) if k not in CONTROLS]
    methods = names + tuple(extra[i] for i in a)
    check(len(methods) == len(set(methods)))
    historical = old["totals"][j]
    add = more["totals"][:, a].copy()
    for ch in [0, 2, 5]:
        # Pool on exactly the original teacher denominators after independent replication.
        expected = historical[:, 0:1, :, ch]
        check(np.all(historical[:, :, :, ch] == expected))
        check(np.max(np.abs(add[:, :, :, ch] - expected)) < 1e-8)
        add[:, :, :, ch] = expected
    totals = np.concatenate([historical, add], axis=1)
    original = old["mass"][j]
    mass = np.concatenate([original[:, :-1], more["mass"][:, a], original[:, [-1]]], axis=1)
    check(totals.shape == (2, len(methods), 406, 6) and mass.shape == (2, len(methods) + 1, 406, 4))
    check(np.isfinite(totals).all() and (totals >= 0).all() and np.isfinite(mass).all())
    check((totals[:, :, :, 5] == 48 * old["lengths"]).all())
    return BookPanel(methods, totals, mass, old["owner"], old["lengths"])


def menus(methods, training, bills):
    field = {k for k in training if training[k] == {1}}
    direct = {k for k in training if training[k] == {0}}
    check(len(direct) == 31 and len(field) == 10 and direct | field == set(bills))
    check(all(bills[k] == {399360} for k in set(training) - {"direct"}))
    check(bills["direct"] == {399360, 399362})
    direct.remove("direct")
    families = {}
    original = field | direct
    families.update(
        derivative=field, values=direct, archived=original, archived_mask=original | {"direct"}
    )
    adapted = set()
    published = set()
    for m in ("rms", "surgeon"):
        all_compact = {k for k in methods if k.startswith(m + "_")}
        plain = {k for k in all_compact if k.endswith(("_published", "_demo", "_paper"))}
        tuned = {k for k in all_compact if k.endswith("_tuned")}
        check(len(plain) >= 4 and len(tuned) == 2)
        families[m + "_fixed"] = plain
        families[m + "_validation"] = tuned
        families[m + "_all"] = all_compact
        adapted.update(all_compact)
        published.update(plain)
    check((original | adapted | {"direct"}) == set(methods))
    families.update(
        published=published,
        competitors=adapted,
        all_direct=direct | adapted,
        same_bytes=original | adapted,
        with_mask=set(methods),
    )
    for k in methods:
        check(k not in families)
        families[k] = {k}
    return {
        f: np.array([j for j, k in enumerate(methods) if k in members])
        for f, members in families.items()
    }


def lines(points, names):
    """Lower envelope of two-setting cost pairs. Compare recorded floating sums exactly."""
    check(len(points) == len(names) > 0 and np.shape(points) == (len(names), 2))
    check(len(names) == len(set(names)) and np.isfinite(points).all() and np.min(points) >= 0)
    by = {}
    for xy, k in zip(points, names, strict=True):
        t = tuple(Fraction.from_float(float(v)) for v in xy)
        by.setdefault(t, []).append(k)
    winners = []
    for (x, y), methods in by.items():
        lo, hi = Fraction(0), Fraction(1)
        for u, v in by:
            # x+p(y-x) <= u+p(v-u).
            den = (y - x) - (v - u)
            if den > 0:
                hi = min(hi, (u - x) / den)
            elif den < 0:
                lo = max(lo, (u - x) / den)
            elif x > u:
                hi = Fraction(-1)
            if hi <= lo:
                break
        if lo < hi:
            winners.append((lo, hi, tuple(sorted(methods))))
    winners.sort()
    check(winners and winners[0][0] == 0 and winners[-1][1] == 1)
    check(all(u[1] == v[0] for u, v in zip(winners, winners[1:], strict=False)))
    return winners


def draws(owner, mode):
    if mode == "questions":
        x = resample(owner)
        check(np.all(x.sum(axis=1) == len(owner)))
        return x
    check(mode == "books")
    kinds, labels = np.unique(owner, return_inverse=True)
    check(len(kinds) >= 2)
    raw = np.random.default_rng(62573).integers(len(kinds), size=(10000, len(kinds)))
    times = np.stack([np.sum(raw == i, axis=1) for i in range(len(kinds))], axis=1)
    return times[:, labels].astype("i")


def aggregate(weights, totals):
    """Point estimate first, then paired resamples, for the four components of relative error."""
    weights = np.asarray(weights, dtype="d")
    a = np.concatenate((np.ones((1, weights.shape[1])), weights), axis=0)
    check(totals.shape[0] == 2 and totals.shape[2] == a.shape[1])
    out = []
    for t in totals:
        for i in (0, 2):
            check(np.all(t[:, :, i] == t[0, :, i]))
    for i in (0, 2):
        numerator = np.stack([a @ t[:, :, i + 1].T for t in totals])
        denominator = np.stack([a @ t[0, :, i] for t in totals])
        check((denominator > 0).all())
        out.append((numerator, denominator))
    return out


def errors(pair, rate):
    check(0 <= rate <= 1)
    a, d = pair
    if rate == 0 or rate == 1:
        return np.sqrt(a[int(rate)] / d[int(rate), :, None])
    return np.sqrt(((1 - rate) * a[0] + rate * a[1]) / ((1 - rate) * d[0] + rate * d[1])[:, None])


def champions(raw, choices, names):
    i = choices[np.argmin(raw[:, choices], axis=1)]
    values = raw[np.arange(len(i)), i]
    return names[i[0]], values


def effect(left, right):
    """Positive if the left reader has smaller relative error. Reoptimize both menus."""
    a, x = left
    b, y = right
    d = (y - x) * 100
    check(d.ndim == 1 and len(d) > 2000 and np.isfinite(d).all())
    lo, hi, wide_lo, wide_hi = np.quantile(d[1:], [0.025, 0.975, 0.00625, 0.99375])
    return dict(
        first=a,
        second=b,
        first_error_pct=100 * x[0],
        second_error_pct=100 * y[0],
        gain_pp=d[0],
        lo_pp=lo,
        hi_pp=hi,
        four_lo_pp=wide_lo,
        four_hi_pp=wide_hi,
        positive=int(np.sum(d[1:] > 0)),
        draws=len(d) - 1,
    )
