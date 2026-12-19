"""Reselect the complete direct comparison on every paired whole-book draw."""

import numpy as np

from .crocus import UNITS, valid
from .crocus_orders import NAMES, ORDERS, SIMPLE

SEED = 4086123
DRAWS = 10000


def sumrows(entries, alt, books):
    bound = {(r["method"], int(r["book"])): r for r in entries}
    valid(len(bound) == len(entries))
    return [bound[alt, int(j)] for j in books]


def load(rows, bounds, static, prev, books, alt):
    n = len(books)
    b = sumrows(bounds, alt, books)
    a = {(int(t["book"]), t["policy"]): t for t in rows if t["method"] == alt}
    valid(len(a) == n * len(NAMES) and len(books) == len(set(books)))
    v = {(int(t["book"]), t["unit"] + "_" + t["policy"]): t for t in prev if t["method"] == alt}
    labels = sorted({k for i, k in v})
    valid(len(labels) == 27 and len(v) == n * len(labels))

    def matrix(d, keys):
        return np.array(
            [[[int(d[i, k][f]) for f in ("calls", "words")] for k in keys] for i in books],
            dtype="d",
        )

    chosen = matrix(a, NAMES)
    older = matrix(v, labels)
    prior = ["single_" + key for key in labels]
    fixed = ["order_" + "".join(map(str, k)) for k in ORDERS]
    names = [*fixed, *prior, *NAMES]
    valid(len(set(names)) == len(names))
    all_work = np.concatenate([static, older, chosen], axis=1)
    valid(np.array_equal(all_work[:, 0], all_work[:, names.index("first")]))
    work = np.concatenate([all_work, (all_work @ [64.0, 1.0])[:, :, None]], axis=2)
    for k in NAMES:
        j = names.index(k)
        for t, i in enumerate(books):
            r = a[i, k]
            valid(int(r["n"]) == 30 and int(r["peak"]) <= 224 and int(r["blend"]) == work[t, j, 2])
    c = np.array([[int(t[u]) for u in UNITS] for t in b])
    d = np.array([[int(t["unlimited_" + u]) for u in UNITS] for t in b])
    valid(
        (d <= c).all()
        and (c[:, None, :] <= work[:, : len(fixed)]).all()
        and (c[:, None, :] <= chosen_all(work)).all()
    )
    valid(all(int(r["n"]) == 30 for r in b))
    return names, work, c, d


def chosen_all(work):
    return work[:, -len(NAMES) :]


def minima(names, x, include):
    ids = [j for j, k in enumerate(names) if include(k)]
    valid(ids)
    best = x[:, ids].min(1)
    return best, names[ids[int(x[0, ids].argmin())]], len(ids)


def summary(rows, bounds, static, prev, books, alt, draws=DRAWS):
    names, work, c, d = load(rows, bounds, static, prev, books, alt)
    direct = {*SIMPLE, *("ordered_" + u for u in UNITS)}
    weights = np.vstack(
        [
            np.ones(len(books)),
            np.random.default_rng(SEED).multinomial(
                len(books), np.full(len(books), 1 / len(books)), draws
            ),
        ]
    )
    table = []
    comparisons = []
    for h, unit in enumerate(UNITS):
        allcost = weights @ np.ascontiguousarray(work[:, :, h])
        total = allcost[0]

        def pool(rule, allcost=allcost):
            return minima(names, allcost, rule)

        best = {
            "720": pool(lambda k: k.startswith("order_")),
            "single": pool(lambda k: k.startswith("single_")),
            "direct": pool(lambda k: k.startswith(("order_", "single_")) or k in direct),
            "all": pool(lambda k: True),
        }
        for k in NAMES:
            i = names.index(k)
            v = work[:, i].sum(0)
            valid(total[i] == v[h])
            table.append(
                dict(
                    method=alt,
                    unit=unit,
                    policy=k,
                    questions=30 * len(books),
                    calls=int(v[0]),
                    words=int(v[1]),
                    blend=int(v[2]),
                    bill=int(v[h]),
                    least=int(c[:, h].sum()),
                    unlimited=int(d[:, h].sum()),
                    close=int(
                        sum(
                            int(r["equal_" + unit])
                            for r in rows
                            if r["method"] == alt and r["policy"] == k
                        )
                    ),
                    pieces=sum(
                        int(r["pieces"]) for r in rows if r["method"] == alt and r["policy"] == k
                    ),
                    peak=max(
                        int(r["peak"]) for r in rows if r["method"] == alt and r["policy"] == k
                    ),
                )
            )
        ref = 30 * len(books)
        for k in ("ordered_" + unit, "adaptive_" + unit, "uniform_" + unit, "least", "unlimited"):
            if k == "least":
                est = weights @ c[:, h]
            elif k == "unlimited":
                est = weights @ d[:, h]
            else:
                est = allcost[:, names.index(k)]
            groups = ("720", "single") if k.startswith("ordered_") else ("720", "single", "direct")
            if k in ("least", "unlimited"):
                groups += ("all",)
            for tag in groups:
                other, top, n = best[tag]
                delta = (other - est) / ref
                q = np.quantile(delta[1:], (0.025, 0.975, 0.025 / 15, 1 - 0.025 / 15))
                comparisons.append(
                    dict(
                        method=alt,
                        unit=unit,
                        subject=k,
                        against=tag,
                        competitors=n,
                        top=top,
                        n=ref,
                        cost=int(est[0]),
                        rival=int(other[0]),
                        ratio=other[0] / est[0],
                        delta=delta[0],
                        lo=q[0],
                        hi=q[1],
                        sim_lo=q[2],
                        sim_hi=q[3],
                        positive=int((delta[1:] > 0).sum()),
                        draws=draws,
                        seed=SEED,
                    )
                )
    return table, comparisons
