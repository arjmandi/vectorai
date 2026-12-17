"""Audit changes caused by preparation. Requalify all time comparisons by book."""

import sys

import numpy as np

from src.data import OUT, RESULTS
from src.guten import check
from src.guten_price import price_draws
from src.sparse_budget import INDEX
from src.sparse_rank import METHODS
from src.velocity_store import check_seals

from .common import write
from .defer_live_report import choose_best, compare
from .defer_report import band
from .guten_live_report import COLUMNS, PAID
from .reader_replay import records
from .sparse_grade import path, views
from .sparse_live import ALL, PRIMARY
from .sparse_live_grade import HITS, TABLE, ledger
from .sparse_select import budget
from .veto_views import arrays

SEED = 201234
REPS = 10000


def load():
    check_seals(
        "SPARSE-LIVE-REPORT-CODE",
        "SPARSE-LIVE-GRADES",
        "SPARSE-TEST-HITS",
        "SPARSE-REPORT",
        "DEFER-LIVE-REPORT-CODE",
        "DEFER-LIVE-GRADES",
        "DEFER-LIVE-DELIVERIES",
        "DEFER-LIVE-REPORT",
    )
    data, names, lookup = ledger()
    h = arrays(HITS)["hits"]
    check(
        h.dtype == bool
        and h.shape == data["starts"].shape
        and (h[:, :, :, 1:] >= h[:, :, :, :-1]).all()
    )
    screens = records(TABLE + "screens")
    setup = {r["book"]: r for r in records(TABLE + "books")}
    old = arrays(OUT / "defer-live.npz")
    old["hits"] = arrays(OUT / "defer-live-hits.npz")["hits"]
    check([int(t["book"]) for t in screens] == old["book"].tolist())

    def numbers(k):
        x = np.array([[float(lookup[m["book"], name][k]) for name in names] for m in screens])
        check((x >= 0).all() and np.isfinite(x).all())
        return x

    bills = {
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
    for k, tags in (
        ("seconds", "encode search read format"),
        ("joint", "model prepare other"),
        ("read", "issue rank resolve decide"),
    ):
        check(np.allclose(bills[k], sum(bills[t] for t in tags.split()), rtol=0, atol=1e-8))
    check((bills["tokens"] <= bills["padded"]).all() and (bills["seconds"] > 0).all())
    extra = {
        k: np.array([float(setup[m["book"]][k]) for m in screens])
        for k in (
            "parsing",
            "setup",
            "encoding",
            "load",
            "text",
            "dictionary",
            "library",
            "offsets",
            "vectors",
        )
    }
    data["hits"] = h
    return data, names, bills, extra, old


def summary(data, names, bills, extra, old):
    draws = price_draws(SEED, REPS, 60)
    old_ref = list(old["methods"]).index("bounded")
    f = names.index(ALL)
    target = draws @ old["hits"][:, old_ref].sum((1, 2))
    hits = draws @ data["hits"].sum((2, 3))
    check(target[0] == 2736)
    dense = np.array([v.startswith("dense.") for v in names])
    fixed = np.array([".fixed" in v for v in names])
    common = extra["parsing"] + extra["setup"]
    warm = bills["seconds"]
    cold = warm + common[:, None] + extra["encoding"][:, None] * dense
    start = {"warm": draws @ warm, "new": draws @ cold}
    valid = {}
    winners = []
    for k, t in start.items():
        w, ok = choose_best(hits, t, fixed, target, hits[:, f])
        valid[k] = w
        for i, name in [(-1, "empty"), *enumerate(names)]:
            if i >= 0 and not fixed[i]:
                continue
            winners.append(
                dict(condition=k, method=name, chosen=int(w[0] == i), draws=int((w[1:] == i).sum()))
            )
        check(sum(x["draws"] for x in winners if x["condition"] == k) == REPS)
    basic, cost, limits, comparisons = [], [], [], []
    for j, key in enumerate(names):
        record = data["hits"][:, j]
        delta = record.astype(int) - data["hits"][:, f]
        scores = record.sum((0, 1))
        actual = band("diff", (hits[:, j] - hits[:, f]) / 54)
        earlier = band("old", (hits[:, j] - target) / 54)
        confident = actual["diff_low"] >= -1 and earlier["old_low"] >= -1
        basic.append(
            dict(
                method=key,
                primary=int(key == PRIMARY),
                fixed=int(fixed[j]),
                n=1800,
                views=5400,
                short=int(scores[0]),
                mid=int(scores[1]),
                long=int(scores[2]),
                hits=int(scores.sum()),
                fraction=record.mean(),
                gained=(delta > 0).sum(),
                lost=(delta < 0).sum(),
                qualifies=int(ok[0, j]),
                confident=int(confident),
                sample_pass=ok[1:, j].sum(),
                **actual,
                **earlier,
                seconds=start["warm"][0, j],
                throughput=1800 / start["warm"][0, j],
                new=start["new"][0, j],
                **{k: int(bills[k][:, j].sum()) for k in (*PAID, "reply", "syntax", "waves")},
            )
        )
        cost.append(
            dict(
                method=key,
                **{
                    k: v[:, j].sum()
                    for k, v in bills.items()
                    if k not in (*PAID, "reply", "syntax", "waves")
                },
                **{
                    k: (v.sum() if dense[j] or k not in ("encoding", "load", "vectors") else 0.0)
                    for k, v in extra.items()
                },
            )
        )
        for condition, t in start.items():
            w = valid[condition]
            ratio = compare(t, w, j, None)
            speed = band("ratio", ratio)
            passed = ok[0, j] and w[0] >= 0 and ratio[0] >= 2
            reliable = passed and confident and speed["ratio_n"] == REPS and speed["ratio_low"] >= 2
            limits.append(
                dict(
                    method=key,
                    condition=condition,
                    control=names[w[0]] if w[0] >= 0 else None,
                    eligible=int(ok[0, j]),
                    confidence=int(confident),
                    **speed,
                    sample=int(passed),
                    reliable=int(reliable),
                    joint_draws=int((ok[1:, j] & (ratio[1:] >= 2)).sum()),
                    must_cut=t[0, j] - 0.5 * t[0, w[0]] if w[0] >= 0 else None,
                )
            )
        for a, other in enumerate(names):
            if a == j:
                continue
            shift = data["starts"][:, j] != data["starts"][:, a]
            change = record.astype(int) - data["hits"][:, a]
            comparisons.append(
                dict(
                    method=key,
                    control=other,
                    changed=shift.any(-1).sum(),
                    starts=shift.sum(),
                    gains=(change > 0).sum(),
                    losses=(change < 0).sum(),
                    **band("points", (hits[:, j] - hits[:, a]) / 54),
                    **{
                        k: v
                        for name, t in start.items()
                        for k, v in band(name, t[:, a] / t[:, j]).items()
                    },
                )
            )
    return dict(
        summary=basic, components=cost, limits=limits, comparisons=comparisons, winners=winners
    )


def origin(data, names, old):
    z = views("test")
    h = arrays(path("test"))["hits"]
    logs = []
    for j, key in enumerate(names):
        mode, rule = key.split(".")
        if mode == "dense":
            tag = "bounded" if key == ALL else rule
            t = old["methods"].tolist().index(tag)
            src = old["hits"][:, t]
            starts = old["starts"][:, t]
            ids = old["ids"][:, t]
            order = old["history"][:, t]
            delta = ids != data["ids"][:, j]
            slots = int(delta.sum())
            first = int(delta[:, :, 0].sum())
            changed = int(delta.any(2).sum())
            membership = int(
                (np.sort(ids, axis=2) != np.sort(data["ids"][:, j], axis=2)).any(2).sum()
            )
            count = (order > 0).sum(-1)
            tokens = old["work"][:, t, :, :, 0].sum()
            source = "other writer"
        else:
            t = METHODS.index(mode)
            count, _, spent = budget(z, t).trace(INDEX[rule])
            count = count.reshape(60, 30)
            tokens = spent.sum()
            pos = (np.arange(60)[:, None], t, np.arange(30)[None, :], count)
            src = h[pos]
            starts = z["starts"][pos]
            slots = first = changed = membership = 0
            source = "shared replies"
        diff = data["hits"][:, j].astype(int) - src
        shift = data["starts"][:, j] != starts
        reads = (data["history"][:, j] > 0).sum(-1)
        if mode != "dense":
            check((reads == count).all() and tokens == data["work"][:, j, :, :, 0].sum())
        logs.append(
            dict(
                method=key,
                source=source,
                previous=src.sum(),
                current=data["hits"][:, j].sum(),
                gained=(diff > 0).sum(),
                lost=(diff < 0).sum(),
                different=shift.any(-1).sum(),
                starts=shift.sum(),
                changed=changed,
                slots=slots,
                first=first,
                membership=membership,
                counts=(count != reads).sum(),
                old_tokens=tokens,
                tokens=data["work"][:, j, :, :, 0].sum(),
            )
        )
    return logs


def run(verify):
    if verify:
        check_seals("SPARSE-LIVE-REPORT")
    data, names, cost, extra, old = load()
    result = summary(data, names, cost, extra, old)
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
