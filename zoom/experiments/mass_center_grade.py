"""Report decisions under a fixed label-independent choice of key origin."""

import csv
import sys
from itertools import product

import numpy as np

from src.mass_center import (
    CAP,
    MENUS,
    RECORDS,
    TITLES,
    VERSIONS,
    difference,
    emit,
    gradient,
    menus,
    radii,
    read,
)
from src.rays_score import resample
from src.scope_pair import OUT, QUESTIONS, TIMES, check, lock, save, sha, stamp
from src.scope_pair_compact import METHODS
from src.scope_pair_grade import SUBSETS, active, by_passage, weights
from src.title_pair import evaluate

PUBLIC = (
    "RAYS-RESULTS",
    "TITLE-PAIR-RESULTS",
    "SCOPE-PAIR-RESULTS",
    "MASS-CENTER-PLAN",
    "MASS-CENTER-CODE",
    "MASS-CENTER-READ",
)
PRIOR = (24, 27, 32, 41)
FIELDS = (
    "both",
    "right",
    "changed",
    "yes",
    "no",
    "unknown",
    "supported_flips",
    "wins",
    "ties",
    "free_changed",
    "any_changed",
    "assigned_changed",
    "new_both",
    "lost_both",
    "new_win",
    "lost_win",
    "replay_answers",
    "replay_assignment",
)
NPZ = OUT / "mass_center_passages.npz"
FOUR = OUT / "mass_center_books.npz"


def rows(name):
    with (OUT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def private(key):
    from .mass_center_read import DEST

    rec = next(r for r in read("read") if r["sample"] == key)
    p = DEST / f"{key}.npz"
    check(sha(p) == rec["sha"])
    with np.load(p, allow_pickle=False) as z:
        a = dict(z)
    check(stamp(a) == rec["digest"] and np.max(abs(a["correction"] - a["replica"])) < CAP)
    return a


def baseline():
    with np.load(OUT / "rays_panels.npz", allow_pickle=False) as data:
        owner, lengths = data["owner"], data["lengths"]
        names = [*data["methods"], "original"]
        ids = [names.index(k) for k in TITLES]
        times = [list(data["strength"]).index(t) for t in TIMES]
        stored = data["mass"][times][:, ids]
    check(stored.shape == (len(TIMES), len(TITLES), 406, 4))
    check(np.bincount(owner).tolist() == [120, 89, 77, 120])
    return owner, lengths, stored


def summarize(x):
    check(x.ndim == 1 and len(x) > 0)
    finite = x[np.isfinite(x)]
    check(not np.isnan(x).any() and np.min(x) >= 0)
    cut = np.quantile(finite, [0, 0.1, 0.5, 0.9, 1]) if len(finite) else [""] * 5
    return dict(
        n=len(x),
        zero=int(np.sum(x == 0)),
        infinite=len(x) - len(finite),
        minimum=cut[0],
        p10=cut[1],
        median=cut[2],
        p90=cut[3],
        maximum=cut[4],
    )


def scope_panel(owner, labels, g, raw, replica, a):
    check(raw.shape == replica.shape == (len(METHODS), len(TIMES), 2, len(owner), 4))
    keep = g <= 1
    query = a["query"].reshape(len(owner), 4, 384)[:, 1:]
    fields = np.empty((2, len(RECORDS), len(TIMES), len(FIELDS), len(owner)), dtype="i1")
    ok = np.empty((2, len(RECORDS), len(TIMES), 2, len(owner)), dtype=bool)
    report = []
    for i, method in enumerate(RECORDS):
        row = METHODS.index(method)
        writer = 0 if i == 0 else 1 + (i - 1) // 5
        u, v = a["translation"][writer]
        check(u.shape == v.shape == (384,))
        for j, t in enumerate(TIMES):
            dx = gradient(query, labels, keep, t, 12)
            c = t * a["correction"][writer].reshape(2, len(owner), 4)[:, :, 1:]
            c2 = t * a["replica"][writer].reshape(2, len(owner), 4)[:, :, 1:]
            shift = dx @ (u - v)
            before, before2 = raw[row, j, :, :, 1:], replica[row, j, :, :, 1:]
            base = before.argmax(axis=-1)
            truth = (base == labels.T).all(0)
            d = difference(before, labels, keep)
            sign = np.sign(d)
            for k, version in enumerate(VERSIONS):
                now = before + k * c
                second = before2 + k * c2
                check(np.max(abs(now - second)) < CAP)
                pred = now.argmax(axis=-1)
                ok[k, i, j] = right = pred == labels.T
                both = right.all(0)
                dec = difference(now, labels, keep) if k else d
                alt = difference(second, labels, keep)
                s = np.sign(dec)
                err = np.max(abs(dec[keep] - d[keep] - k * shift))
                check(err < CAP)
                check((~both | (g == 3) | (s == 1)).all())
                distance = radii(dec[keep], dx)
                report.append(
                    dict(
                        method=method,
                        strength=t,
                        convention=version,
                        **summarize(distance),
                        norm_pair=np.linalg.norm([u, v]),
                        norm_difference=np.linalg.norm(u - v) / np.sqrt(2),
                        margin_error=err,
                        near=int(np.sum(abs(dec[keep]) <= 1.0e-10)),
                    )
                )
                counts = dict(
                    both=both,
                    right=right.sum(0),
                    changed=pred[0] != pred[1],
                    yes=(pred == 0).sum(0),
                    no=(pred == 1).sum(0),
                    unknown=(pred == 2).sum(0),
                    supported_flips=keep,
                    wins=s == 1,
                    ties=(s == 0) & keep,
                    free_changed=(pred != base).sum(0),
                    any_changed=(pred != base).any(0),
                    assigned_changed=(s != sign) & keep,
                    new_both=both & ~truth,
                    lost_both=truth & ~both,
                    new_win=(s == 1) & (sign != 1),
                    lost_win=(sign == 1) & (s != 1),
                    replay_answers=(pred != second.argmax(axis=-1)).sum(0),
                    replay_assignment=(s != np.sign(alt)) & keep,
                )
                check(tuple(counts) == FIELDS)
                fields[k, i, j] = np.stack(list(counts.values()))
    names, values = menus(ok)
    check(len(names) == 9 * len(MENUS))
    panel = by_passage(owner, g, dict(totals=fields, limits=values.astype(np.int8)))
    return report, panel


def capture(mode):
    from .scope_pair_grade import LOCKS, signed, targets

    lock(*LOCKS)
    _, _, old = baseline()
    book = private("titles")
    strength = np.array(TIMES)[:, None, None, None]
    new = {key: old + strength * book[key].swapaxes(-1, -2) for key in ("correction", "replica")}
    check(np.max(abs(new["correction"] - new["replica"])) < CAP)
    save(FOUR, new, mode)
    owner, y, g = targets()
    _, x, z = signed()
    notes, panel = scope_panel(owner, y, g, x, z, private("scope"))
    save(NPZ, panel, mode)
    emit("radii", notes, mode)


def limits(t):
    lo, hi = np.quantile(t, [0.025, 0.975])
    return float(lo), float(hi)


def interval(delta, draws):
    a, b = limits(draws * 100)
    return dict(effect=100 * delta, lo=a, hi=b, draws=len(draws))


def titles():
    owner, lengths, old = baseline()
    overall = {
        (r["record"], float(r["strength"])): r
        for r in rows("matching_title_totals")
        if r["record"] in TITLES
    }
    earlier = {
        (r["record"], float(r["strength"]), int(r["left"]), int(r["right"])): r
        for r in rows("matching_title_pairs")
        if r["record"] in TITLES
    }
    w = resample(owner)
    draws = [np.ascontiguousarray(w[:, owner == i], dtype="d") for i in range(4)]
    check(len(w) == 20000 and all((d.sum(axis=1) == d.shape[1]).all() for d in draws))
    with np.load(FOUR, allow_pickle=False) as z:
        x, x2 = z["correction"], z["replica"]
    check(old.shape == x.shape == x2.shape)
    records, detail, diff = [], [], []
    for i, t in enumerate(TIMES):
        for j, method in enumerate(TITLES):
            key = dict(record=method, strength=t)
            a, b, c = old[i, j], x[i, j], x2[i, j]
            s, p, z0 = evaluate(a, owner, lengths, draws)
            r, q, z1 = evaluate(b, owner, lengths, draws)
            _, q2, _ = evaluate(c, owner, lengths)
            truth = overall[method, t]
            check(all(abs(float(truth[k]) - v) < 1.0e-12 for k, v in s.items()))
            changed, discord = 0, 0
            for (left_id, h), item in p.items():
                a0, b0 = item.outcome, q[left_id, h].outcome
                row = earlier[method, t, PRIOR[left_id], PRIOR[h]]
                check(
                    np.bincount(a0.ravel(), minlength=3).tolist()
                    == [int(row[k]) for k in ("wrong", "ties", "correct")]
                )
                changed += int((a0 != b0).sum())
                discord += int((b0 != q2[left_id, h].outcome).sum())
                detail.append(
                    dict(
                        **key,
                        left=PRIOR[left_id],
                        right=PRIOR[h],
                        n=a0.size,
                        stored=a0.mean() / 2,
                        centered=b0.mean() / 2,
                        stored_ties=int((a0 == 1).sum()),
                        centered_ties=int((b0 == 1).sum()),
                        gain=int((b0 > a0).sum()),
                        loss=int((a0 > b0).sum()),
                        same=int((a0 == b0).sum()),
                    )
                )
            pa, pb, pc = [np.argmax(m, axis=1) for m in (a, b, c)]
            wins, loss = (pb == owner) & (pa != owner), (pa == owner) & (pb != owner)
            records.append(
                dict(
                    **key,
                    n=len(owner),
                    stored=s["first"],
                    centered=r["first"],
                    stored_titles=s["distinct"],
                    centered_titles=r["distinct"],
                    stored_winners=" ".join(map(str, np.bincount(pa, minlength=4))),
                    centered_winners=" ".join(map(str, np.bincount(pb, minlength=4))),
                    changed=int((pa != pb).sum()),
                    gains=int(wins.sum()),
                    losses=int(loss.sum()),
                    pairs=s["pairs"],
                    changed_assignments=changed,
                    replay_winners=int((pb != pc).sum()),
                    replay_assignments=discord,
                    stored_average=s["average"],
                    centered_average=r["average"],
                )
            )
            values = (
                (
                    "first",
                    s["first"] / len(owner),
                    r["first"] / len(owner),
                    (w @ (wins.astype(float) - loss)) / len(owner),
                ),
                ("equal_pair", s["average"], r["average"], z1 - z0),
            )
            for metric, u, v, d in values:
                diff.append(
                    dict(
                        **key,
                        metric=metric,
                        stored_pct=u * 100,
                        centered_pct=v * 100,
                        **interval(v - u, d),
                    )
                )
    return dict(titles=records, pairs=detail, title_effects=diff)


def passages():
    prior = {
        (r["method"], int(r["strength"]), r["subset"]): r
        for r in rows("scope_pair_answers")
        if r["method"] in RECORDS
    }
    with np.load(NPZ, allow_pickle=False) as z:
        p, g, size, total, ceil = (z[k] for k in ("passage", "group", "size", "totals", "limits"))
    check(total.shape == (2, 36, 2, len(FIELDS), len(p)) and ceil.shape == (45, 2, len(p)))
    check(size.sum() == QUESTIONS and np.array_equal(np.unique(p), np.arange(664)))
    check(np.bincount(g, weights=size).tolist() == [938, 157, 12, 461])
    check((total >= 0).all() and (total <= size * 2).all() and (ceil <= size).all())
    check((ceil[:, 0] <= ceil[:, 1]).all() and (ceil[:, :, g == 2] == 0).all())

    def attr(name):
        return total[..., FIELDS.index(name), :]

    check(
        np.array_equal(
            attr("yes") + attr("no") + attr("unknown"), np.broadcast_to(size * 2, attr("yes").shape)
        )
    )
    for field in (
        "new_both",
        "lost_both",
        "new_win",
        "lost_win",
        "free_changed",
        "any_changed",
        "assigned_changed",
    ):
        check((attr(field)[0] == 0).all())
    for name, pair in (("both", "both"), ("wins", "win")):
        check(
            np.array_equal(
                attr(name)[1] - attr(name)[0], attr("new_" + pair)[1] - attr("lost_" + pair)[1]
            )
        )
    check((attr("wins") + attr("ties") <= attr("supported_flips")).all())
    check((attr("both")[:, :, :, g <= 1] <= attr("wins")[:, :, :, g <= 1]).all())
    table, oracle, intervals = [], [], []
    weights0 = weights(664)
    tags, _ = menus(np.zeros((2, len(RECORDS), len(TIMES), 2, 1), bool))
    for part in SUBSETS:
        keep = active(g, part)
        n = int(size[keep].sum())
        a = total[..., keep].sum(axis=-1)
        b = ceil[..., keep].sum(axis=-1)
        assign = part not in ("all", "stable")
        for (ver, menu, test, choices), (same, independent) in zip(tags, b, strict=True):
            oracle.append(
                dict(
                    subset=part,
                    convention=ver,
                    menu=menu,
                    strength=test,
                    options=choices,
                    n=n,
                    same=int(same),
                    independent=int(independent),
                    same_pct=same * 100 / n,
                    independent_pct=independent * 100 / n,
                )
            )
        for (k, ver), (i, method), (j, t) in product(
            enumerate(VERSIONS), enumerate(RECORDS), enumerate(TIMES)
        ):
            rec = dict(zip(FIELDS, map(int, a[k, i, j]), strict=True))
            if k == 0:
                known = prior[method, t, part]
                check(
                    n == int(known["n"]) and all(rec[z] == int(known[z]) for z in FIELDS[:9]),
                    method,
                    t,
                    part,
                    rec,
                )
            table.append(
                dict(
                    method=method,
                    strength=t,
                    convention=ver,
                    subset=part,
                    n=n,
                    **rec,
                    both_pct=rec["both"] * 100 / n,
                    accuracy_pct=rec["right"] * 50 / n,
                    assignment_pct=(rec["wins"] + 0.5 * rec["ties"]) * 100 / n if assign else "",
                )
            )
        if part not in ("required", "all"):
            continue

        def pool(matrix, mask=keep):
            # One identical draw of the 664 passages for both conventions, including empty subsets.
            m = np.zeros((664, *matrix.shape[:-1]), dtype="d")
            np.add.at(m, p[mask], np.moveaxis(matrix[..., mask], -1, 0))
            return m

        denominator = weights0 @ pool(size)
        check((denominator > 0).all() and denominator[0] == n)
        credit = dict(both=attr("both"), accuracy=attr("right") / 2)
        if assign:
            credit["assignment"] = attr("wins") + attr("ties") / 2
        for metric, score in credit.items():
            raw = pool(score[1] - score[0]).reshape(664, -1)
            draws = ((weights0 @ raw) / denominator[:, None]).reshape(
                len(denominator), len(RECORDS), len(TIMES)
            )
            for (i, method), (j, t) in product(enumerate(RECORDS), enumerate(TIMES)):
                left, right = score[:, i, j, keep].sum(axis=-1) / n
                check(abs(right - left - draws[0, i, j]) < 1.0e-12)
                intervals.append(
                    dict(
                        method=method,
                        strength=t,
                        subset=part,
                        metric=metric,
                        n=n,
                        stored_pct=left * 100,
                        centered_pct=right * 100,
                        **interval(right - left, draws[1:, i, j]),
                    )
                )
    return dict(answers=table, oracle=oracle, effects=intervals)


def run(stage, mode):
    check(stage in ("capture", "report") and mode in ("export", "verify", "replay"))
    lock(*PUBLIC)
    if stage == "capture":
        check(mode != "replay")
        return capture(mode)
    lock("MASS-CENTER-PANELS")
    if mode != "export":
        lock("MASS-CENTER-RESULTS")
    for get in (titles, passages):
        for key, data in get().items():
            emit(key, data, mode)
            print(key, mode, len(data), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
