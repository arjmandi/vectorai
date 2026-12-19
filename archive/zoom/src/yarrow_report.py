"""Independent, public replay of paired rankings, barriers and lexical differences."""

import numpy as np

from .guten import WIDTHS, check
from .yarrow import LABELS, RULES, SCALES, K, classes, scores


def validate(data):
    n, q, m, k = data["words"].shape
    check((n, q, m, k) == (100, 30, 20, len(K)))
    check(
        set(data)
        == set(
            "counts at cross length minimum distance units cue missing first addr words order split methods".split()
        )
    )
    check(data["order"].shape == (100,) and set(data["order"]) == set(range(100)))
    check(
        data["methods"].shape == (20,)
        and len(set(data["methods"])) == 20
        and data["methods"][-1] == "all"
    )
    check(data["split"].tolist() == ["train"] * 24 + ["val"] * 16 + ["test"] * 60)
    for name in ("counts", "at"):
        check(data[name].shape == (n, q, len(RULES)))
    for name in ("length", "minimum", "distance", "units", "cue", "missing", "cross"):
        check(data[name].shape == (n, q))
    for name in ("first", "addr"):
        check(data[name].shape == (n, q, m) and np.all((data[name] >= 1) & (data[name] <= 21)))
    check((data["counts"] >= data["at"]).all())
    check((data["distance"] <= data["units"]).all() and (data["distance"] >= 0).all())
    check(np.array_equal((data["distance"] == 0) & (data["units"] > 0), data["at"][..., 3]))
    check((data["missing"] <= data["cue"]).all())
    check((data["words"][..., 0] > 0).all() and (np.diff(data["words"], axis=3) > 0).all())
    a, b = classes(data), classes(data, True)
    check((a <= b).all() and ((data["minimum"] == 0) | (a == 0)).all())
    check(np.all((data["first"] == 21) | (a[..., None] == 0)))
    check(np.all((data["first"] <= data["addr"]) | (b[..., None] != 0)))
    return scores(data["first"], data["addr"], data["words"])


def book_rates(data):
    cnt = data["counts"][..., 0]
    for i, book in enumerate(data["order"]):
        yield dict(
            book=int(book),
            split=str(data["split"][i]),
            asked=30,
            empty=int((data["length"][i] == 0).sum()),
            absent=int((cnt[i] == 0).sum()),
            repeated=int((cnt[i] > 1).sum()),
            invalid=0,
            annotated=int(data["at"][i, :, 0].sum()),
            marked=int(cnt[i].sum()),
            length=int(data["length"][i].sum()),
            longest=int(data["length"][i].max()),
        )


def diagnostics(part, data):
    a, b = classes(data), classes(data, True)
    prefix = dict(part=part, n=a.size)
    dist = data["distance"]
    for level, x in (("any", a), ("original", b)):
        for j, label in enumerate((*LABELS, "absent", "all")):
            mask = x == j if j < len(LABELS) else (x > 0 if label == "absent" else x >= 0)

            def count(c, mask=mask):
                return int((mask & c).sum())

            row = dict(
                **prefix,
                where=level,
                kind=label,
                cases=int(mask.sum()),
                raw=count(a == 0),
                original=count(b == 0),
                across=count(data["cross"]),
                units=int(data["units"][mask].sum()),
                edits=int(dist[mask].sum()),
                equal=count(dist == 0),
                one=count(dist == 1),
                two=count(dist == 2),
                three_more=count(dist >= 3),
                cue=count(data["cue"]),
                lost=count(data["missing"]),
            )
            for u, rule in enumerate(RULES):
                row["any_" + rule] = count(data["counts"][..., u] > 0)
                row["same_" + rule] = count(data["at"][..., u])
            for w in WIDTHS:
                row["fits_" + str(w)] = count((data["minimum"] > 0) & (data["minimum"] <= w))
            yield row


def split_losses(part, data):
    a, b = classes(data), classes(data, True)
    for i, method in enumerate(data["methods"]):
        for j, k in enumerate(K):
            found = data["first"][..., i] <= k
            addr = data["addr"][..., i] <= k
            absent = a != 0
            rank = (~absent) & (~found)
            check(int(found.sum() + absent.sum() + rank.sum()) == a.size)
            check(not (rank & addr & (b == 0)).any())

            def hit(c):
                return int(c.sum())

            yield dict(
                part=part,
                method=method,
                k=k,
                n=a.size,
                found=hit(found),
                unavailable=hit(absent),
                outside=hit(rank),
                reached=hit(addr),
                reached_unavailable=hit(addr & absent),
                reached_different=hit(addr & (b != 0)),
                hit_elsewhere=hit(found & ~addr),
                mean_words=data["words"][..., i, j].mean(),
            )


def contrast(rates, methods, part, draws=10000):
    """Use one selection per metric, cutoff and draw. Bounds are in percentage points."""
    n, m, k, s = rates.shape
    check(m == len(methods) > 1 and k == len(K) and s == len(SCALES))
    seed = 281218 + n
    choices = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=draws)
    # Use integer hit counts as input, rather than pre-rounded rates.
    avg = (np.vstack([np.ones(n), choices]) @ rates.reshape(n, -1)).reshape(draws + 1, m, k, s) / (
        30 * n
    )
    for t, name in enumerate(SCALES[:-1]):
        mine = 100 * avg[:, -1, :, t]
        pool = 100 * avg[:, :-1, :, t]
        best = pool.max(axis=1)
        gap = mine - best
        bands = np.quantile(gap[1:], [0.025, 0.975], axis=0)
        level = np.quantile(mine[1:], [0.025, 0.975], axis=0)
        radius = np.quantile(np.abs(gap[1:] - gap[0]).max(axis=1), 0.95)
        for j, width in enumerate(K):
            yield dict(
                part=part,
                measure=name,
                k=width,
                books=n,
                questions=n * 30,
                method=methods[-1],
                mine=mine[0, j],
                mine_lo=level[0, j],
                mine_hi=level[1, j],
                rival=methods[pool[0, :, j].argmax()],
                best=best[0, j],
                delta=gap[0, j],
                lo=bands[0, j],
                hi=bands[1, j],
                simultaneous_lo=gap[0, j] - radius,
                simultaneous_hi=gap[0, j] + radius,
                controls=m - 1,
                draws=draws,
                seed=seed,
            )


def report(data):
    rates = validate(data).sum(1)
    out = {"effects": [], "availability": [], "losses": []}
    for part in ("train", "val", "test", "all"):
        take = (data["split"] == part) | (part == "all")
        sample = {k: (v if k == "methods" else v[take]) for k, v in data.items()}
        out["availability"].extend(diagnostics(part, sample))
        out["losses"].extend(split_losses(part, sample))
        if part in ("test", "all"):
            out["effects"].extend(contrast(rates[take], data["methods"], part))
    return rates, out
