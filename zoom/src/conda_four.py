"""Original quartet membership for every consistency statistic, with paired passage draws."""

from fractions import Fraction

import numpy as np

from .conda_split import WIDTHS, check, rates
from .lilac import ANSWERS
from .lilac_grade import normalized

SEED = 681391
MEASURES = ("accuracy", "quartets", "paraphrase", "scope", "affirmative")
EXTERNAL = (77.5, 43.3, 83.7, 61.8, 54.9)
AT = 3


def tables(raw):
    ids = {}
    sets = {}
    y = []
    owner = []
    for i, r in enumerate(raw):
        p = r["PassageID"]
        j = r["QuestionID"]
        a = r["PassageEditID"]
        key = (ids.setdefault(p, len(ids)), j)
        owner.append(key[0])
        entry = sets.setdefault(key, {})
        check(a not in entry and 0 <= a < 4)
        entry[a] = i
        answer = normalized(r["label"])
        y.append(ANSWERS.index(answer) if answer in ANSWERS else -1)
    complete = [(key[0], [r[t] for t in range(4)]) for key, r in sets.items() if len(r) == 4]
    check(complete)
    bucket, g = zip(*complete, strict=True)
    tag = np.asarray(bucket, dtype=int)
    lookup = np.array(g, "i")
    owners = np.array(owner, "i")
    check(np.all(owners[lookup] == tag[:, None]))
    n = len(ids)
    denom = np.bincount(tag, minlength=n)
    counts = np.stack([np.bincount(owners, minlength=n)] + [denom] * 4, axis=1)
    return dict(
        count=counts, target=np.asarray(y, dtype="i"), owner=owners, index=lookup, bucket=tag
    )


def check_records(raw, votes):
    """Independent intersection of four lists by stable passage and question key."""
    order = list(dict.fromkeys(r["PassageID"] for r in raw))
    place = {p: j for j, p in enumerate(order)}
    keys = list(dict.fromkeys((r["PassageID"], r["QuestionID"]) for r in raw))
    rows = [{} for _ in range(4)]
    word = np.array(ANSWERS)
    answer = np.array([normalized(r["label"]) for r in raw])
    for i, r in enumerate(raw):
        k = r["PassageID"], r["QuestionID"]
        rows[r["PassageEditID"]][k] = i
    members = set.intersection(*(set(d) for d in rows))
    out = np.zeros((len(order), 3, votes.shape[2], len(MEASURES)), dtype="i")
    for slot in range(votes.shape[2]):
        ok = word[votes[:, 1:, slot]] == answer[:, None]
        np.add.at(out[:, :, slot, 0], np.array([place[r["PassageID"]] for r in raw]), ok)
        if slot == 0:
            kept = [k for k in keys if k in members]
            home = np.array([place[k[0]] for k in kept])
            cols = np.asarray([[d[k] for k in kept] for d in rows])
        original = ok[cols[0]]
        np.add.at(out[:, :, slot, 1], home, np.all(ok[cols], axis=0))
        for j in (1, 2, 3):
            np.add.at(out[:, :, slot, j + 1], home, original & ok[cols[j]])
    return out


def evaluate(layout, votes):
    counts = layout["count"]
    a = layout["index"]
    b = layout["bucket"]
    y = layout["target"]
    check(votes.shape[:2] == (len(y), 4) and votes.min() >= 0 and votes.max() < 3)
    v = np.zeros((len(counts), 3, votes.shape[-1], len(MEASURES)), "i")
    for i in range(0, votes.shape[-1], 64):
        block = slice(i, i + 64)
        hit = votes[:, 1:, block] == y[:, None, None]
        np.add.at(v[:, :, block, 0], layout["owner"], hit)
        base = hit[a[:, 0]]
        all_hits = base.copy()
        for k in (1, 2, 3):
            also = hit[a[:, k]]
            np.add.at(v[:, :, block, 1 + k], b, base & also)
            all_hits &= also
        np.add.at(v[:, :, block, 1], b, all_hits)
    check((v[..., 1, None] <= v[..., 2:]).all() and (v <= counts[:, None, None, :]).all())
    check(counts.max() <= 255)
    return v.astype("u1")


def projected(counts, values, folds, names, menu):
    """Pooled and equal-file maxima each select one rule on the full comparison."""
    check(
        values.shape == (len(folds), 3, len(names), len(MEASURES)) and len(set(names)) == len(names)
    )
    check((values <= counts[:, None, None]).all() and np.all(counts[:, 1:] == counts[:, 1:2]))
    check(set(folds) == set(range(1, 6)))
    den = np.stack([counts[folds == i].sum(0) for i in range(1, 6)])
    sums = np.stack([values[folds == i].sum(0) for i in range(1, 6)])
    out = []
    for m, metric in enumerate(MEASURES):
        for j, w in enumerate(WIDTHS):
            a, b, d, c, gap = rates(sums[:, j, :, m], den[:, m])
            for role, ix in menu.items():
                p = max(ix, key=lambda i: a[i])
                q = max(ix, key=lambda i: b[i])
                pooled = Fraction(a[p], d)
                mean = Fraction(b[q], c)
                check(abs(pooled - mean) <= gap)
                out.append(
                    dict(
                        metric=metric,
                        width=w,
                        role=role,
                        eligible=len(ix),
                        rule=names[p],
                        equal_rule=names[q],
                        correct=a[p],
                        n=d,
                        pct=float(100 * pooled),
                        equal_pct=float(100 * mean),
                        bound_pp=float(100 * gap),
                        external_paper=EXTERNAL[m],
                        descriptive_pp=float(100 * pooled) - EXTERNAL[m],
                    )
                )
    return out


def weighted_draws(w, signals):
    """Nonnegative counts keep every sum in the exact-integer range of binary32."""
    check(signals.ndim == 3 and signals.shape[1] == 3 and signals.shape[0] == w.shape[1])
    check(signals.dtype.kind in "iu" and (signals >= 0).all() and w.dtype == np.float32)
    check((w >= 0).all() and (w == np.floor(w)).all())
    check(float(w.sum(1).max()) * int(signals.max()) < 2**24)
    return (w @ signals.reshape(len(signals), -1).astype("f")).reshape(len(w), 3, -1)


def paired(counts, values, menu, draws=10000, block=128):
    size = len(counts)
    check(
        size > 0
        and block > 0
        and values.shape[0:2] == (size, 3)
        and np.all(values <= counts[:, None, None, :])
    )
    w = np.ones((draws + 1, size), "f")
    rng = np.random.default_rng(SEED)
    for i in range(1, len(w), 500):
        dest = w[i : i + 500]
        dest[:] = rng.multinomial(size, [1 / size] * size, len(dest))
    check((w.sum(1) == size).all())
    n = w.astype("d") @ counts.astype("d")
    check((n > 0).all())
    out = []
    group = menu["strongest"]
    for m, metric in enumerate(MEASURES):
        den = n[:, m, None]
        # Slices preserve (sources, widths, methods).
        simple = weighted_draws(
            w, values[..., m][:, :, [menu[k][0] for k in ("gradient", "direct")]]
        )
        candidate, direct = [simple[:, :, j].astype("d") for j in range(2)]
        best = direct.copy()
        for i in range(0, len(group), block):
            other = weighted_draws(w, values[..., m][:, :, group[i : i + block]]).max(2)
            np.maximum(best, other, out=best)
        for k, ref in (("direct", direct), ("strongest", best)):
            diff = 100 * (candidate - ref) / den
            table = np.column_stack([diff, diff.mean(1)])
            for j, label in enumerate((*WIDTHS, "mean")):
                d = table[1:, j]
                lo, hi, left, right = np.quantile(d, [0.025, 0.975, 0.025 / 4, 1 - 0.025 / 4])
                out.append(
                    dict(
                        metric=metric,
                        against=k,
                        width=label,
                        n=int(den[0, 0]),
                        delta=table[0, j],
                        lo=lo,
                        hi=hi,
                        family_lo=left,
                        family_hi=right,
                        better=int((d > 0).sum()),
                        ties=int((d == 0).sum()),
                        draws=draws,
                        seed=SEED,
                    )
                )
    return out
