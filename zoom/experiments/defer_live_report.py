"""Public numerical analysis of complete live requests and separately charged setup."""

import sys

import numpy as np

from src.data import OUT, RESULTS
from src.defer_service import OLD
from src.guten import check
from src.guten_price import price_draws
from src.velocity_store import check_seals

from .common import write
from .defer_live_grade import HITS, TABLE, ledger
from .defer_report import band, gather
from .defer_views import FILE, check_view, methods
from .guten_live_report import COLUMNS, PAID
from .reader_replay import records
from .veto_views import arrays

SEED = 201231
REPS = 10000


def load():
    check_seals(
        "DEFER-LIVE-REPORT-CODE",
        "DEFER-LIVE-GRADES",
        "DEFER-REPORT-CODE",
        "DEFER-VIEWS",
        "GUTEN-LIVE-GRADES",
        "GUTEN-LIVE-DELIVERIES",
        "GUTEN-LIVE-REPORT-CODE",
        "GUTEN-TEST-INSPECTION-HITS",
    )
    data, names, primary, lookup = ledger()
    h = arrays(HITS)["hits"]
    check(
        h.dtype == bool
        and h.shape == data["starts"].shape
        and np.all(h[:, :, :, 1:] >= h[:, :, :, :-1])
    )
    screens = records(TABLE + "screens")
    setup = {r["book"]: r for r in records(TABLE + "books")}
    old = arrays(OUT / "guten-live.npz")
    old["hits"] = arrays(OUT / "guten-live-hits.npz")["hits"]
    check([int(t["book"]) for t in screens] == old["book"].tolist())

    def numbers(k):
        x = np.array(
            [[float(lookup[m["book"], name][k] or 0.0) for name in names] for m in screens]
        )
        check((x >= 0).all() and np.isfinite(x).all())
        return x

    x = {
        k: numbers(k)
        for k in (
            "seconds",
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
    check(
        np.allclose(
            x["seconds"], x["encode"] + x["search"] + x["read"] + x["format"], rtol=0, atol=1e-8
        )
    )
    check(np.allclose(x["joint"], x["model"] + x["prepare"] + x["other"], rtol=0, atol=1e-8))
    new = [k not in OLD for k in names]
    check(
        np.allclose(
            x["read"][:, new],
            (x["issue"] + x["rank"] + x["resolve"] + x["decide"])[:, new],
            rtol=0,
            atol=1e-8,
        )
    )
    check((x["tokens"] <= x["padded"]).all() and (x["seconds"] > 0).all())
    extra = {
        k: np.array([float(setup[m["book"]][k]) for m in screens])
        for k in ("open", "setup", "index", "encode")
    }
    check(np.allclose(extra["index"], extra["open"] + extra["setup"], rtol=0, atol=1e-8))
    data["hits"] = h
    return data, names, primary, x, extra, old


def choose_best(hits, time, fixed, original, full):
    # All totals are numbers of hits across 5,400 equally weighted views.
    minimum = np.maximum(original, full) - 54
    ok = hits >= minimum[:, None]
    allowed = ok & np.asarray(fixed)[None, :]
    best = np.argmin(np.where(allowed, time, np.inf), axis=1)
    valid = allowed.any(1)
    return np.where(valid, best, -1), ok


def compare(x, controls, j, i):
    a = x[:, j]
    f = controls if i is None else np.full(len(a), i)
    return np.where(f >= 0, x[np.arange(len(a)), f] / a, np.nan)


def summary(z, names, primary, bills, extra, old):
    draws = price_draws(SEED, REPS, 60)
    old_ref = list(old["methods"]).index("bounded")
    f = names.index("bounded")
    target = draws @ old["hits"][:, old_ref].sum((1, 2))
    hits = draws @ z["hits"].sum((2, 3))
    t = draws @ bills["seconds"]
    opened = t + (draws @ extra["index"])[:, None]
    cold = opened + (draws @ extra["encode"])[:, None]
    check(target[0] == 2736)
    fixed = [j >= 3 and k != "choose" for j, k in enumerate(names)]
    w, eligible = choose_best(hits, t, fixed, target, hits[:, f])
    winners = [
        dict(method=name, times=int((w[1:] == i).sum()), first=int(w[0] == i))
        for i, name in [(-1, "empty"), *enumerate(names)]
        if i < 0 or fixed[i]
    ]
    check(sum(v["times"] for v in winners) == REPS)
    basic = []
    comparisons = []
    decisions = []
    costs = []
    seq = np.arange(len(t))
    for j, key in enumerate(names):
        record = z["hits"][:, j]
        delta = record.astype(int) - z["hits"][:, f]
        scores = record.sum((0, 1))
        actual = band("diff", (hits[:, j] - hits[:, f]) / 54)
        historical = band("prior_diff", (hits[:, j] - target) / 54)
        precise = actual["diff_low"] >= -1 and historical["prior_diff_low"] >= -1
        basic.append(
            dict(
                method=key,
                primary=int(key == primary),
                fixed=int(fixed[j]),
                n=1800,
                views=5400,
                short=scores[0],
                mid=scores[1],
                long=scores[2],
                hits=scores.sum(),
                fraction=record.mean(),
                gained=(delta > 0).sum(),
                lost=(delta < 0).sum(),
                qualifies=int(eligible[0, j]),
                confident=int(precise),
                sample_pass=eligible[1:, j].sum(),
                **actual,
                **historical,
                seconds=t[0, j],
                throughput=1800 / t[0, j],
                with_index=opened[0, j],
                cold=cold[0, j],
                **{k: int(bills[k][:, j].sum()) for k in (*PAID, "reply", "syntax", "waves")},
            )
        )
        cost = {
            k: v[:, j].sum()
            for k, v in bills.items()
            if k not in (*PAID, "reply", "syntax", "waves")
        }
        cost.update(
            book_open=extra["open"].sum(),
            index=extra["index"].sum(),
            embed_book=extra["encode"].sum(),
        )
        costs.append(dict(method=key, **cost))
        if j < 3 or key in ("choose", "fixed3", "fixed6"):
            for i, control in [*enumerate(names), (None, "reselected")]:
                if i == j:
                    continue
                here = w if i is None else np.full(len(t), i)
                valid = here >= 0
                spot = here[0]
                r = compare(t, w, j, i)
                contrast = np.where(valid, (hits[:, j] - hits[seq, here]) / 54, np.nan)
                shift = None
                gains = losses = moved = weighted = None
                if spot >= 0:
                    shift = z["starts"][:, j] != z["starts"][:, spot]
                    moved = shift.any(-1).sum()
                    weighted = shift.sum()
                    d = record.astype(int) - z["hits"][:, spot]
                    gains, losses = (d > 0).sum(), (d < 0).sum()
                row = dict(
                    method=key,
                    control=control,
                    compared=names[spot] if spot >= 0 else None,
                    changed=moved,
                    starts=weighted,
                    gains=gains,
                    losses=losses,
                    **band("ratio", r),
                    **band("opened", compare(opened, w, j, i)),
                    **band("cold", compare(cold, w, j, i)),
                    **band("points", contrast),
                )
                comparisons.append(row)
                if i is None:
                    passed = eligible[0, j] and valid[0] and r[0] >= 2
                    strong = passed and precise and row["ratio_n"] == REPS and row["ratio_low"] >= 2
                    decisions.append(
                        dict(
                            method=key,
                            primary=int(key == primary),
                            control=row["compared"],
                            eligible=int(eligible[0, j]),
                            quality_bounds=int(precise),
                            speed=row["ratio"],
                            low=row["ratio_low"],
                            high=row["ratio_high"],
                            valid=row["ratio_n"],
                            sample=int(passed),
                            strong=int(strong),
                            joint_draws=int((eligible[1:, j] & (r[1:] >= 2)).sum()),
                            must_cut=t[0, j] - 0.5 * t[0, spot] if spot >= 0 else None,
                        )
                    )
    return dict(
        summary=basic, comparisons=comparisons, winners=winners, limits=decisions, components=costs
    )


def origin(data, names, old):
    bank = arrays(FILE)
    raw = gather(bank, check_view())
    old_names = list(old["methods"])
    new_names = [p.name for p in methods()[0]]
    out = []
    base = old_names.index("bounded")
    for j, name in enumerate(names):
        different = data["ids"][:, j] != old["ids"][:, base]
        item = []
        if name in new_names:
            i = new_names.index(name)
            item.append(
                (
                    "forecast",
                    bank["starts"][:, i],
                    bank["gain"][:, i],
                    bank["turn"][:, i],
                    raw["hits"][:, i],
                )
            )
        if name in old_names:
            i = old_names.index(name)
            item.append(
                (
                    "old_live",
                    old["starts"][:, i],
                    old["gain"][:, i],
                    old["history"][:, i],
                    old["hits"][:, i],
                )
            )
        for source, x, y, p, h in item:
            changed = data["starts"][:, j] != x
            same_order = ~different.any(-1)
            shift = changed.any(-1)
            different_set = (
                np.sort(data["ids"][:, j], axis=2) != np.sort(old["ids"][:, base], axis=2)
            ).any(-1)
            delta = data["hits"][:, j].astype(int) - h
            out.append(
                dict(
                    method=name,
                    against=source,
                    rank=different.any(-1).sum(),
                    set=different_set.sum(),
                    columns=different.sum(),
                    score=(data["gain"][:, j] != y).any(-1).sum(),
                    paid=((data["history"][:, j] > 0) != (p > 0)).any(-1).sum(),
                    addresses=changed.sum(),
                    moved=shift.sum(),
                    moved_without_ranking=(shift & same_order).sum(),
                    moved_with_ranking=(shift & ~same_order).sum(),
                    gains=(delta > 0).sum(),
                    losses=(delta < 0).sum(),
                )
            )
    return out


def run(verify):
    if verify:
        check_seals("DEFER-LIVE-REPORT")
    data, names, primary, cost, extra, old = load()
    result = summary(data, names, primary, cost, extra, old)
    result["origin"] = origin(data, names, old)
    for k, rows in result.items():
        name = TABLE + k
        if not verify:
            check(not (RESULTS / (name + ".csv")).exists())
            write(name, rows)
        check(
            records(name) == [{a: "" if b is None else str(b) for a, b in r.items()} for r in rows]
        )
        print("verified", name, len(rows))


if __name__ == "__main__":
    check(sys.argv[1:] in (["export"], ["verify"]))
    run(sys.argv[1] == "verify")
