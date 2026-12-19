"""Title-paired inference, oracle limits, word coverage and ranking changes."""

import numpy as np

from .book_roots import SPANS, check
from .book_roots_grade import CONTROLS, LEVELS, cuts
from .book_roots_read import DIRECT, MODEL, PRIMARY, RAWDIRECT
from .novel_control_data import CAPS

FRONT = ("unpacked", *DIRECT)
LENGTHS = {"ranks": LEVELS, **CAPS}
DRAWS = 10000


def weights(book, seed=143215):
    labels, index, count = np.unique(book, return_inverse=True, return_counts=True)
    m = len(labels)
    check(m >= 2)
    rng = np.random.default_rng(seed)
    q = rng.multinomial(m, np.full(m, 1.0 / m), size=DRAWS)
    return labels, index, count, np.vstack((np.ones(m), q)) / m


def group_by_title(x, idx, counts):
    r = np.zeros((len(counts),) + x.shape[1:], dtype="d")
    np.add.at(r, idx, x)
    return r / counts.reshape((-1,) + (1,) * (x.ndim - 1))


def groups(panel):
    original = panel["labels"]
    p = panel.get("groups", np.array(["empty"] * len(original)))
    check(len(set(original)) == len(original))
    keys = list(original)
    sets = {
        "simple": list(FRONT),
        "packed": list(DIRECT),
        "archived_rank": [s for s in RAWDIRECT[1:] if s != "path"],
        "drawn": list(CONTROLS),
        "any_reader": list(keys),
    }
    if "groups" in panel:
        check(len(keys) == 442)
        other = keys[len(MODEL) + len(RAWDIRECT) :]
        check(len(other) == 386 and "path_cost" in other)
        sets["archive"] = other
        sets["plain_schedule"] = [
            k
            for k, g in zip(keys, p, strict=True)
            if k in other and g not in ("share", "field_free", "field_paid", "blocks")
        ]
        sets["all_direct"] = [*FRONT, *sets["plain_schedule"]]
    else:
        sets["all_direct"] = [*FRONT, *sets["archived_rank"]]
    for k in (
        PRIMARY,
        "fixed24",
        "analytic_limit",
        "sparse33",
        "sparse65537",
        "known33",
        "weighted",
        "once",
        "cosine",
        "unpacked",
        "book_bm",
        "book_dense",
        "book_late",
        "cross_both_local",
        "path_cost",
        "regression",
        "single_ddim",
        "misplaced",
    ):
        if k in keys:
            sets[k] = [k]
    for b in SPANS[1:]:
        for k in (PRIMARY, "weighted"):
            sets[f"{k}_s{b}"] = [f"{k}_s{b}"]
    check(all(sets.values()))
    return {k: np.asarray([keys.index(v) for v in group], dtype=int) for k, group in sets.items()}


def opponents(label):
    shared = [
        "simple",
        "packed",
        "weighted",
        "once",
        "cosine",
        "unpacked",
        "fixed24",
        "analytic_limit",
        "book_bm",
        "book_dense",
        "book_late",
        "cross_both_local",
        "archived_rank",
        "all_direct",
        "drawn",
        "sparse33",
        "sparse65537",
        "known33",
        "regression",
        "single_ddim",
        "misplaced",
    ]
    if label != "ranks":
        shared += ["archive", "plain_schedule", "path_cost"]
    result = [(PRIMARY, k) for k in shared]
    for b in SPANS[1:]:
        other = f"{PRIMARY}_s{b}"
        result.extend([(PRIMARY, other), (other, f"weighted_s{b}")])
    result.extend([("analytic_limit", "weighted"), ("sparse65537", "sparse33")])
    return result


def trajectories(data, labels, picks, w):
    """Within each draw choose both one best fixed rule and the best at each limit."""
    n, m, d = data.shape
    check(n == w.shape[1] and m == len(labels))
    cache = {}
    summary = data.mean(0)
    for k, idx in picks.items():
        best = idx[np.argmax(summary[idx], axis=0)]
        fixed = idx[np.argmax(summary[idx].mean(1))]
        names = [str(labels[t]) for t in best] + ["per_level", str(labels[fixed])]
        cache[k] = (names, np.empty((len(w), d + 2)))
    for i in range(0, len(w), 96):
        z = w[i : i + 96]
        cube = (z @ data.reshape(n, -1)).reshape(len(z), m, d)
        for k, idx in picks.items():
            dest = cache[k][1][i : i + len(z)]
            if len(idx) == 1:
                dest[:, :d] = cube[:, idx[0], :]
                dest[:, d] = dest[:, :d].mean(1)
                dest[:, d + 1] = dest[:, d]
            else:
                x = cube[:, idx, :]
                dest[:, :d] = np.max(x, axis=1)
                dest[:, d] = dest[:, :d].mean(1)
                dest[:, d + 1] = np.max(x.mean(2), axis=1)
    return cache


def progress(x, y, extra, nlevels):
    names, a = x
    peers, b = y
    d = (a - b) * 100
    check(len(a) == len(b) == DRAWS + 1)
    levels = list(LENGTHS[extra["schedule"]])
    check(len(levels) == nlevels)
    radius = np.quantile(np.max(np.abs(d[1:, :nlevels] - d[0, :nlevels]), axis=1), 0.95)
    lo, hi = np.quantile(d[1:], [0.025, 0.975], axis=0)
    for i, k in enumerate([*levels, "mean", "fixed"]):
        yield dict(
            **extra,
            cap=k,
            first=names[i],
            second=peers[i],
            first_pct=100 * a[0, i],
            second_pct=100 * b[0, i],
            gain_pp=d[0, i],
            lo_pp=lo[i],
            hi_pp=hi[i],
            simultaneous_lo=d[0, i] - radius if i < nlevels else "",
            simultaneous_hi=d[0, i] + radius if i < nlevels else "",
            draws=DRAWS,
            wins=(d[1:, i] > 1e-10).sum(),
            wins_all=(np.min(d[1:, :nlevels], axis=1) > 1e-10).sum(),
        )


def report(tag, data):
    sizes = LENGTHS[tag]
    labels = data["labels"]
    options = groups(data)
    tests = opponents(tag)
    raw, paired, individual = [], [], []
    for population, mask in cuts(data).items():
        block = data["book"][mask]
        ids, idx, count, w = weights(block)
        req = data["required"][mask, None, None]
        hits = data["hits"][mask]
        check((hits <= req).all() and (np.diff(hits.astype("i"), axis=2) >= 0).all())
        parts = dict(any=hits > 0, complete=hits == req, fraction=hits / req)
        metrics = {k: group_by_title(v, idx, count) for k, v in parts.items()}
        spent = group_by_title(data["used"][mask], idx, count)
        shown = group_by_title(data["count"][mask], idx, count)
        meta = dict(schedule=tag, part=population, books=len(ids), n=len(block))
        means = {k: v.mean(0) for k, v in metrics.items()}
        totals = {k: v.sum(0) for k, v in parts.items()}
        plain = len(MODEL) + len(RAWDIRECT)
        for j, k in enumerate(labels[:plain]):
            for h, cap in enumerate(sizes):
                raw.append(
                    dict(
                        **meta,
                        rule=k,
                        cap=cap,
                        any_pct=means["any"][j, h] * 100,
                        complete_pct=means["complete"][j, h] * 100,
                        fraction_pct=means["fraction"][j, h] * 100,
                        any=int(totals["any"][j, h]),
                        complete=int(totals["complete"][j, h]),
                        pooled_fraction_pct=100 * totals["fraction"][j, h] / len(block),
                        mean_words=spent[:, j, h].mean(),
                        paragraphs=shown[:, j, h].mean(),
                    )
                )
        for metric, vals in metrics.items():
            if metric == "fraction" or (metric == "any" and tag != "ranks"):
                continue
            cache = trajectories(vals, labels, options, w)
            for a, b in tests:
                info = dict(**meta, metric=metric, arm=a, rival=b, choices=len(options[b]))
                paired.extend(progress(cache[a], cache[b], info, len(sizes)))
        if population != "all":
            continue
        for bi, u in enumerate(ids):
            take = block == u
            for key in (
                PRIMARY,
                "weighted",
                "unpacked",
                "cosine",
                "fixed24",
                "once",
                "sparse33",
                "sparse65537",
                "book_bm",
                "book_late",
                "cross_both_local",
                "path",
            ):
                j = list(labels).index(key)
                for h, cap in enumerate(sizes):
                    individual.append(
                        dict(
                            book=int(u),
                            schedule=tag,
                            cap=cap,
                            n=int(take.sum()),
                            rule=key,
                            any=int(parts["any"][take, j, h].sum()),
                            complete=int(parts["complete"][take, j, h].sum()),
                            fraction=metrics["fraction"][bi, j, h],
                            words=spent[bi, j, h],
                        )
                    )
    return raw, paired, individual


def single(x):
    lo, hi = np.quantile(x[1:], [0.025, 0.975])
    return x[0], lo, hi


def limits(panel, data):
    results = []
    changes = []
    counts = []
    names = list(panel["labels"])
    stages = panel["hits"][:, :, 1] > 0
    compared = {
        k: stages[:, names.index(k)]
        for k in (
            PRIMARY,
            "cosine",
            "unpacked",
            "weighted",
            "once",
            "fixed24",
            "book_bm",
            "book_dense",
            "book_late",
            "cross_both_local",
            "sparse33",
            "sparse65537",
        )
    }
    check(np.array_equal(compared[PRIMARY], data["legacy"]))
    family = (
        "ideal_lower",
        "ideal_upper",
        "loose_lower",
        "loose_upper",
        "explicit",
        "legacy_union",
        "span_union",
    )
    agree = panel["top"]
    for part, mask in cuts(panel).items():
        labels, index, titles, w = weights(panel["book"][mask])
        scope = dict(part=part, n=int(mask.sum()), books=len(labels))
        for band in ("ideal", "loose"):
            safe = data[band + "_sure"][mask]
            maybe = data[band + "_maybe"][mask]
            counts.append(
                dict(
                    **scope,
                    band=band,
                    slots=3 * mask.sum(),
                    sure=int(safe.sum()),
                    possible=int(maybe.sum()),
                    inconclusive=int(np.sum(safe != maybe)),
                    can_change=int((maybe > 3).sum()),
                    stable=int((maybe == 3).sum()),
                    first_witness=int(data[band + "_first"][mask].max()),
                )
            )
        for key in family:
            x = data[key][mask]
            vals = w @ group_by_title(x, index, titles)
            for other, y0 in compared.items():
                y = y0[mask]
                side = w @ group_by_title(y, index, titles)
                delta, lo, hi = single(100 * (vals - side))
                results.append(
                    dict(
                        **scope,
                        opportunity=key,
                        comparison=other,
                        success=int(x.sum()),
                        other=int(y.sum()),
                        new=int((x & ~y).sum()),
                        lost=int((y & ~x).sum()),
                        title_pct=100 * vals[0],
                        other_pct=100 * side[0],
                        gain_pp=delta,
                        lo_pp=lo,
                        hi_pp=hi,
                        draws=DRAWS,
                    )
                )
        for k0, peers in [
            (PRIMARY, names),
            ("sparse33", list(CONTROLS)),
            ("fixed24", ["weighted", "once", "sparse33", PRIMARY]),
        ]:
            i = names.index(k0)
            for alt in peers:
                j = names.index(alt)
                if i == j:
                    continue
                same = np.all(agree[mask, i] == agree[mask, j], axis=1)
                gain = stages[mask, j] & ~stages[mask, i]
                loss = (~stages[mask, j]) & stages[mask, i]
                check(not (same & (gain | loss)).any())
                changes.append(
                    dict(
                        **scope,
                        start=k0,
                        alternative=alt,
                        same=int(same.sum()),
                        changed=int((~same).sum()),
                        gained=int(gain.sum()),
                        lost=int(loss.sum()),
                        net=int(gain.sum()) - int(loss.sum()),
                    )
                )
    return results, changes, counts
