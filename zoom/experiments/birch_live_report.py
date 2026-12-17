"""Separate identical-output acceleration from adaptive value at matched quality."""

import sys

import numpy as np

from src.birch import METHODS
from src.data import OUT, RESULTS
from src.grove import SOURCE
from src.guten import check
from src.guten_price import frontier, price_draws
from src.pool import METHODS as POOL
from src.sparse_budget import INDEX
from src.velocity_store import check_seals

from .birch_board import OLD, TITLE
from .birch_grade import path, views
from .birch_live import TABLE
from .birch_live_grade import HITS, ledger
from .birch_select import budget
from .common import write
from .defer_live_report import choose_best, compare
from .defer_prices import cheapest
from .defer_report import band, div
from .guten_live_report import COLUMNS, PAID
from .pool_grade import path as earlier_path
from .pool_grade import views as earlier_views
from .pool_live import ALL
from .pool_live_report import verify_purchases
from .reader_replay import records
from .veto_views import arrays

SEED = 201245
REPS = 10000


def load():
    check_seals(
        "BIRCH-LIVE-REPORT-CODE",
        "BIRCH-LIVE-GRADES",
        "POOL-LIVE-REPORT",
        "POOL-LIVE-REPORT-CODE",
        "BIRCH-REPORT",
        "BIRCH-TEST-HITS",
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
    check(original.sum() == 2736 and len(names) == 60)
    data["hits"] = h
    return names, h, bills, original, dense, origin(names, data)


def origin(names, data):
    tables = {
        False: (views("test"), arrays(path("test"))["hits"]),
        True: (earlier_views("test"), arrays(earlier_path("test"))["hits"]),
    }
    rows = []
    for j, key in enumerate(names):
        mode, rule = key.split(".")
        k = POOL.index(SOURCE) if mode == OLD else METHODS.index(mode)
        z, h = tables[mode == OLD]
        p = INDEX[rule]
        counts, _, paid = budget(z, k).trace(p)
        counts = counts.reshape(60, 30)
        pos = np.arange(60)[:, None], k, np.arange(30)[None, :], counts
        prior = h[pos]
        x = data["history"][:, j]
        w = data["work"][:, j]
        verify_purchases(z, k, p, x, w)
        used = (x > 0).sum(2)
        tokens = int(w[..., 0].sum())
        if p.family in ("fixed", "initial"):
            check((counts == used).all() and int(paid.sum()) == tokens)
        now = data["hits"][:, j]
        different = data["starts"][:, j] != z["starts"][pos]
        check(different[now != prior].all())
        rows.append(
            dict(
                method=key,
                previous=int(prior.sum()),
                hits=int(now.sum()),
                gained=int((now & ~prior).sum()),
                lost=int((prior & ~now).sum()),
                moved=int(different.sum()),
                queries=int(different.any(-1).sum()),
                counts=int((used != counts).sum()),
                extra=int(np.maximum(used - counts, 0).sum()),
                fewer=int(np.maximum(counts - used, 0).sum()),
                old_tokens=int(paid.sum()),
                tokens=tokens,
            )
        )
    return rows


def contrasts(names, h, bills, rng):
    time = rng @ bills["seconds"]
    macs = rng @ bills["macs"]
    packed = rng @ bills["issued"]
    v = rng @ h.sum((2, 3))
    adapted = [i for i, k in enumerate(names) if not k.split(".")[1].startswith("fixed") or i == 0]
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


def price(names, hits, times, fixed, original, dense):
    tests = [j for j in range(len(names)) if j == 0 or not fixed[j]]
    options = [k for k, t in zip(names, fixed, strict=True) if t]
    base = np.maximum(original, dense)
    high = np.maximum(base, hits[:, fixed].max(1))
    out = []
    control = []
    mix = []
    for j in tests:
        price = times[:, j]
        minimum = times[:, fixed].min(1)
        possible = price >= minimum
        score, i, k, p = frontier(times[:, fixed], hits[:, fixed], np.maximum(price, minimum))
        gain = band("gain", np.where(possible, (hits[:, j] - score) / 54, np.nan))
        reverse, _, _, _ = cheapest(hits[:, fixed], times[:, fixed], hits[:, j], 5400)
        mix.append(
            dict(
                method=names[j],
                first=options[i[0]] if possible[0] else None,
                second=options[k[0]] if possible[0] else None,
                share=p[0] if possible[0] else None,
                expected=score[0] if possible[0] else None,
                **gain,
                **band("ratio", reverse / price),
            )
        )
    for title, goal in (("primary", base), ("strict", high)):
        w, qualified = choose_best(hits, times, fixed, goal, dense)
        winners = times[np.arange(len(times)), w]
        for i, k in [(-1, "empty"), *enumerate(names)]:
            if i < 0 or fixed[i]:
                control.append(
                    dict(
                        condition=title,
                        method=k,
                        chosen=int(w[0] == i),
                        times=int((w[1:] == i).sum()),
                    )
                )
        min_cost, left, right, p = cheapest(hits[:, fixed], times[:, fixed], goal - 54, 5400)
        valid = np.isfinite(min_cost[0])
        for j, limit in zip(tests, mix, strict=True):
            raw = compare(times, w, j, None)
            diff = (hits[:, j] - goal) / 54
            change = band("change", diff)
            speed = band("ratio", raw)
            known = w[0] >= 0
            good = bool(qualified[0, j])
            sample = bool(known and good and raw[0] >= 2)
            reliable = (
                sample
                and speed["ratio_n"] == len(w) - 1
                and speed["ratio_low"] >= 2
                and change["change_low"] >= -1
                and limit["gain_n"] == len(w) - 1
                and limit["gain_low"] > 0
                and limit["gain"] is not None
                and limit["gain"] > 0
            )
            out.append(
                dict(
                    condition=title,
                    method=names[j],
                    primary=int(j == 0),
                    fixed=int(fixed[j]),
                    threshold=int(goal[0] - 54),
                    qualifies=int(good),
                    sample=int(sample),
                    reliable=int(reliable),
                    n_pass=int(qualified[1:, j].sum()),
                    control=names[w[0]] if known else None,
                    fixed_seconds=winners[0] if known else None,
                    remaining=times[0, j] - winners[0] / 2 if known else None,
                    **change,
                    **speed,
                    left=options[left[0]] if valid else None,
                    right=options[right[0]] if valid else None,
                    share=p[0] if valid else None,
                    minimum=min_cost[0] if valid else None,
                    **band("mixture", min_cost / times[:, j]),
                )
            )
    return dict(limits=out, winners=control, mixtures=mix)


def summarize(names, h, bills, original, dense, draws):
    v = draws @ h.sum((2, 3))
    t = draws @ bills["seconds"]
    tag = records(TITLE)
    check([k["service"] for k in tag] == names and int(tag[0]["primary"]) == 1)
    fixed = np.array([r["fixed"] == "1" for r in tag])
    old = draws @ original.sum((1, 2))
    other = draws @ dense.sum((1, 2))
    out = price(names, v, t, fixed, old, other)
    rows, components = [], []
    charges = (*PAID, "reply", "syntax", "waves", "macs", "issued")
    for j, k in enumerate(names):
        a, b, c = h[:, j].sum((0, 1))
        z = bills["seconds"][:, j]
        rows.append(
            dict(
                method=k,
                primary=int(j == 0),
                fixed=int(fixed[j]),
                reason=tag[j]["reason"],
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
        **out, summary=rows, components=components, comparisons=contrasts(names, h, bills, draws)
    )


def main(verify):
    if verify:
        check_seals("BIRCH-LIVE-REPORT")
    *args, origin = load()
    result = summarize(*args, price_draws(SEED, REPS, 60))
    result["origin"] = origin
    for k, data in result.items():
        name = TABLE + k
        if not verify:
            check(not (RESULTS / (name + ".csv")).exists())
            write(name, data)
        check(
            records(name) == [{a: "" if b is None else str(b) for a, b in r.items()} for r in data]
        )
        print("verified", name, len(data))


if __name__ == "__main__":
    check(sys.argv[1:] in (["export"], ["verify"]))
    main(sys.argv[1] == "verify")
