"""Cost of choosing, buying and delivering nested quotations from 60 books."""

import sys

import numpy as np

from src.data import OUT
from src.grove import SOURCE
from src.guten import check
from src.guten_price import price_draws
from src.pool import METHODS as POOL
from src.velocity_store import check_seals

from .birch_live_report import price
from .cedar_live import TABLE, board, learning
from .cedar_live_grade import HITS, ledger
from .cedar_report import validate
from .defer_live_report import choose_best, compare
from .defer_report import band, div
from .guten_live_report import COLUMNS, PAID
from .pool_grade import path, views
from .pool_live import ALL
from .reader_replay import records
from .veto_views import arrays

SEED = 201279
REPS = 10000


def load():
    check_seals(
        "CEDAR-LIVE-REPORT-CODE",
        "CEDAR-LIVE-GRADES",
        "POOL-LIVE-REPORT",
        "POOL-LIVE-REPORT-CODE",
        "BIRCH-LIVE-REPORT-CODE",
        "CEDAR-REPORT",
        "LARCH-REPORT",
        "POOL-TEST-HITS",
        "POOL-LIVE-DELIVERIES",
        "DEFER-LIVE-DELIVERIES",
        "DEFER-LIVE-GRADES",
        "DEFER-LIVE-REPORT-CODE",
        "DEFER-PRICES-CODE",
    )
    data, names, lookup = ledger()
    h = arrays(HITS)["hits"]
    check(
        h.dtype == bool
        and h.shape == data["starts"].shape
        and (h[:, :, :, 1:] >= h[:, :, :, :-1]).all()
    )
    screens = records(TABLE + "screens")

    def numbers(k):
        x = np.array([[float(lookup[r["book"], name][k]) for name in names] for r in screens])
        check(x.shape == (60, len(names)) and (x >= 0).all() and np.isfinite(x).all())
        return x

    bills = {
        k: numbers(k)
        for k in (
            "seconds",
            "macs",
            "issued",
            "fallback",
            *COLUMNS,
            *PAID,
            "issue",
            "reply",
            "syntax",
            "waves",
            "rank",
            "resolve",
        )
    }
    for k, tags in (
        ("seconds", "encode search read format"),
        ("joint", "model prepare other"),
        ("read", "issue rank resolve decide"),
    ):
        check(np.allclose(bills[k], sum(bills[t] for t in tags.split()), rtol=0, atol=1e-8))
    check((bills["tokens"] <= bills["padded"]).all() and (bills["seconds"] > 0).all())
    bills["host"] = bills["seconds"] - bills["encode"] - bills["issue"]
    bills["neural"] = bills["encode"] + bills["issue"]
    check((bills["host"] > 0).all())
    old = arrays(OUT / "defer-live.npz")
    previous = arrays(OUT / "pool-live.npz")
    prior = arrays(OUT / "pool-live-hits.npz")["hits"]
    check([int(t["book"]) for t in screens] == old["book"].tolist() == previous["book"].tolist())
    original = arrays(OUT / "defer-live-hits.npz")["hits"][
        :, old["methods"].tolist().index("bounded")
    ]
    dense = prior[:, previous["methods"].tolist().index(ALL)]
    check(original.sum() == 2736 and len(names) == 30)
    data["hits"] = h
    return names, h, bills, original, dense, data


def origin(names, data):
    schedules = board()
    models = learning(schedules)
    z = views("test")
    h = arrays(path("test"))["hits"]
    k = POOL.index(SOURCE)
    s, t = (z[key][:, k].reshape(-1, 32) for key in ("initial", "reply"))
    costs = z["bill"][:, k]
    rows = []
    for j, key in enumerate(names):
        p = schedules[key]
        a, _ = p.purchase(s, lambda i, c: t[i, c], models)
        taken = a.seen.reshape(60, 30, 32)
        old = a.counts.reshape(60, 30)
        pos = np.arange(60)[:, None], k, np.arange(30)[None, :], old
        prior = h[pos]
        x = data["history"][:, j]
        w = data["work"][:, j]
        observed = x > 0
        check(np.array_equal(w[..., 0], np.where(observed, costs, 0)))
        check(np.array_equal(w[..., 1], observed.astype("i4")))
        used = observed.sum(2)
        tokens = int(w[..., 0].sum())
        if p.family == "fixed":
            check(np.array_equal(used, old))
        now = data["hits"][:, j]
        different = data["starts"][:, j] != z["starts"][pos]
        check(different[now != prior].all())
        rows.append(
            dict(
                method=key,
                previous=prior.sum(),
                hits=now.sum(),
                gained=(now & ~prior).sum(),
                lost=(prior & ~now).sum(),
                moved=different.sum(),
                queries=different.any(-1).sum(),
                counts=(used != old).sum(),
                extra=np.maximum(used - old, 0).sum(),
                fewer=np.maximum(old - used, 0).sum(),
                old_tokens=costs[taken].sum(),
                tokens=tokens,
            )
        )
    return rows


def matches(names, data, bills):
    items = []
    for base, rival in (
        ("twice_sort_8", "twice_merge_8"),
        ("twice_sort_8", "twice_enclose_8"),
        ("twice_sort_128", "twice_merge_128"),
        ("twice_sort_128", "twice_enclose_128"),
        ("twice_merge_4096", "twice_enclose_4096"),
        ("twice_enclose_8", "twice_enclose_128"),
        ("twice_enclose_128", "twice_enclose_4096"),
        ("twice_enclose_128", "twice_enclose_0"),
        ("heat_option", "fixed7"),
        ("one_sort_8", "step_sort_8"),
    ):
        i, j = (names.index(k) for k in (base, rival))
        both = (data["history"][:, i] > 0) & (data["history"][:, j] > 0)
        rows = {k: np.count_nonzero(v[:, i] != v[:, j]) for k, v in data.items()}
        y = data["hits"][:, i]
        x = data["hits"][:, j]
        items.append(
            dict(
                reference=base,
                other=rival,
                overlap=both.sum(),
                shared=np.count_nonzero(both & (data["paid"][:, i] != data["paid"][:, j])),
                gained=(x & ~y).sum(),
                lost=(y & ~x).sum(),
                ratio=bills["seconds"][:, i].sum() / bills["seconds"][:, j].sum(),
                **rows,
            )
        )
    return items


def fastest(names, hits, times, original, dense, fixed):
    items = []
    for k, target in (
        ("primary", np.maximum(original, dense)),
        ("strict", np.maximum(np.maximum(original, dense), hits[:, fixed].max(1))),
    ):
        own = {
            i for i, name in enumerate(names) if name.startswith("twice_") and name.endswith("_8")
        }
        for label, use in (
            ("distinct", np.array([i not in own for i in range(len(names))])),
            ("earlier", np.array([name in ("second_1_8_5", "next_1_8_6") for name in names])),
            ("fixed", fixed),
        ):
            w, accepted = choose_best(hits, times, use, target, dense)
            observed = compare(times, w, 0, None)
            loss = (hits[:, 0] - target) / 54
            chosen = names[w[0]] if w[0] >= 0 else None
            items.append(
                dict(
                    condition=k,
                    comparison=label,
                    method=names[0],
                    target=target[0] - 54,
                    passed=int(accepted[0, 0]),
                    control=chosen,
                    missing=int((w[1:] < 0).sum()),
                    seconds=times[0, 0],
                    against=times[0, w[0]] if chosen else None,
                    **band("loss", loss),
                    **band("ratio", observed),
                )
            )
    return items


def contrasts(names, h, bills, rng):
    time = rng @ bills["seconds"]
    macs = rng @ bills["macs"]
    packed = rng @ bills["issued"]
    v = rng @ h.sum((2, 3))
    adapted = [i for i, k in enumerate(names) if not k.startswith("fixed") or i == 0]
    out = []
    for j in adapted:
        for i, k in enumerate(names):
            if i == j:
                continue
            diff = h[:, j].astype(int) - h[:, i]
            out.append(
                dict(
                    method=names[j],
                    control=k,
                    corrected=int((diff > 0).sum()),
                    spoiled=int((diff < 0).sum()),
                    **band("gain", (v[:, j] - v[:, i]) / 54),
                    **band("ratio", div(time[:, i], time[:, j])),
                    **band("work", div(macs[:, i], macs[:, j])),
                    **band("device", div(packed[:, i], packed[:, j])),
                )
            )
    return out


def summarize(names, h, bills, original, dense, draws):
    v = draws @ h.sum((2, 3))
    t = draws @ bills["seconds"]
    tag = records(TABLE + "board")
    check([k["service"] for k in tag] == names and int(tag[0]["primary"]) == 1)
    fixed = np.array([r["fixed"] == "1" for r in tag])
    old = draws @ original.sum((1, 2))
    other = draws @ dense.sum((1, 2))
    out = price(names, v, t, fixed, old, other)
    rows, components = [], []
    charges = (*PAID, "fallback", "reply", "syntax", "waves", "macs", "issued")
    for j, k in enumerate(names):
        a, b, c = h[:, j].sum((0, 1))
        z = bills["seconds"][:, j]
        rows.append(
            dict(
                method=k,
                primary=int(j == 0),
                fixed=int(fixed[j]),
                planner=tag[j]["solver"],
                bins=int(tag[j]["bins"]),
                short=a,
                mid=b,
                long=c,
                hits=int(a + b + c),
                qualifies=int(v[0, j] >= max(old[0], other[0]) - 54),
                **band("old", (v[:, j] - old) / 54),
                **band("full", (v[:, j] - other) / 54),
                seconds=z.sum(),
                qps=1800 / z.sum(),
                **{s: int(bills[s][:, j].sum()) for s in charges},
            )
        )
        components.append(
            dict(method=k, **{s: x[:, j].sum() for s, x in bills.items() if s not in charges})
        )
    return dict(
        **out,
        fastest=fastest(names, v, t, old, other, fixed),
        summary=rows,
        components=components,
        comparisons=contrasts(names, h, bills, draws),
    )


def main(verify):
    if verify:
        check_seals("CEDAR-LIVE-REPORT")
    *args, data = load()
    result = summarize(*args, price_draws(SEED, REPS, 60))
    names, h, bills, old, dense = args
    result["origin"] = origin(names, data)
    result["matched"] = matches(names, data, bills)
    result["grades"] = []
    for i, book in enumerate(records(TABLE + "screens")):
        for j, k in enumerate(names):
            x, y, z = h[i, j].sum(0)
            result["grades"].append(
                dict(
                    book=book["book"],
                    method=k,
                    short=x,
                    mid=y,
                    long=z,
                    hits=x + y + z,
                    original=old[i].sum(),
                    dense=dense[i].sum(),
                )
            )
    for key, rows in result.items():
        validate(TABLE + key, rows, verify)


if __name__ == "__main__":
    check(sys.argv[1:] in (["export"], ["verify"]))
    main(sys.argv[1] == "verify")
