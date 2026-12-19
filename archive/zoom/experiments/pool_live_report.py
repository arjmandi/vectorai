"""Audit changes caused by preparation. Requalify all time comparisons by book."""

import sys

import numpy as np

from src.data import OUT, RESULTS
from src.guten import check
from src.guten_price import price_draws
from src.pool import METHODS
from src.pool_service import MODES
from src.sparse_budget import INDEX
from src.velocity_store import check_seals

from .common import write
from .defer_live_report import choose_best, compare
from .defer_report import band
from .guten_live_report import COLUMNS, PAID
from .pool_grade import path, views
from .pool_live import ALL, PRIOR, schedule
from .pool_live_grade import HITS, TABLE, ledger
from .pool_select import budget
from .reader_replay import records
from .veto_views import arrays

SEED = 201239
REPS = 10000


def load():
    check_seals(
        "POOL-LIVE-REPORT-CODE",
        "POOL-LIVE-GRADES",
        "POOL-TEST-HITS",
        "POOL-REPORT",
        "SPARSE-LIVE-GRADES",
        "SPARSE-LIVE-DELIVERIES",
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
    old = arrays(OUT / "sparse-live.npz")
    old["hits"] = arrays(OUT / "sparse-live-hits.npz")["hits"]
    values = arrays(OUT / "defer-live.npz")
    original = arrays(OUT / "defer-live-hits.npz")["hits"][
        :, values["methods"].tolist().index("bounded")
    ]
    check(np.array_equal(old["book"], values["book"]))
    old["reference"] = original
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
            "text",
            "dictionary",
            "library",
            "offsets",
            "vectors",
        )
    }
    costs = {(r["book"], r["mode"]): r for r in records(TABLE + "writing")}
    mem = {(r["book"], r["mode"]): r for r in records(TABLE + "memories")}
    check(len(costs) == len(mem) == 300)
    for k, r in costs.items():
        check(mem[k]["sha"] == r["sha"] and mem[k]["vectors"] == setup[k[0]]["vectors"])
    extra["encoding"] = np.array(
        [[float(costs[m["book"], n.split(".")[0]]["encoding"]) for n in names] for m in screens]
    )
    check(extra["encoding"].shape == (60, 30) and (extra["encoding"] > 0).all())
    data["hits"] = h
    return data, names, bills, extra, old


def feasible(q, p, eligible):
    """Require q + x p >= 0 for each eligible competitor, x = 1 / batches."""
    check(q.shape == p.shape == eligible.shape and (eligible.any(1)).all())
    bound = np.divide(-q, p, out=np.zeros_like(q), where=p != 0)
    lo = np.maximum(0, np.where(eligible & (p > 0), bound, -np.inf).max(1))
    hi = np.minimum(1, np.where(eligible & (p < 0), bound, np.inf).min(1))
    impossible = (eligible & (p == 0) & (q < 0)).any(1)
    return lo, hi, (lo <= hi) & (hi > 0) & ~impossible


def reuse(names, times, prep, fixed, ok):
    rows = []
    for group, mask in (
        ("fastest", ok & fixed[None, :]),
        ("prior", np.broadcast_to(np.array(names) == PRIOR, ok.shape)),
    ):
        check(mask.any(1).all())
        for j, k in enumerate(names):
            if fixed[j] or k == PRIOR:
                continue
            lo, hi, yes = feasible(times - 2 * times[:, j, None], prep - 2 * prep[:, j, None], mask)
            for n in (1, 2, 4, 8, 16, 64, 256, 1024, 0):
                charge = times + prep / n if n else times
                best = np.argmin(np.where(mask, charge, np.inf), axis=1)
                rate = charge[np.arange(len(times)), best] / charge[:, j]
                if n:
                    check(np.all((rate < 2) | yes))
                rows.append(
                    dict(
                        method=k,
                        group=group,
                        batches=n,
                        control=names[best[0]],
                        eligible=int(ok[0, j]),
                        possible=int(yes[0]),
                        least=(1 / hi[0] if yes[0] else None),
                        most=(1 / lo[0] if yes[0] and lo[0] > 0 else None),
                        draws=int((yes[1:] & ok[1:, j]).sum()),
                        **band("ratio", rate),
                    )
                )
    return rows


def summary(data, names, bills, extra, old):
    draws = price_draws(SEED, REPS, 60)
    _, primary = schedule()
    f = names.index(ALL)
    target = draws @ old["reference"].sum((1, 2))
    hits = draws @ data["hits"].sum((2, 3))
    check(target[0] == 2736)
    fixed = np.array([".fixed" in v for v in names])
    common = extra["parsing"] + extra["setup"]
    warm = bills["seconds"]
    cold = warm + common[:, None] + extra["encoding"]
    start = {"warm": draws @ warm, "new": draws @ cold}
    valid = {}
    high = np.maximum(target, hits[:, fixed].max(1))
    winners = []
    for k, t in list(start.items()):
        start["strict_" + k] = t
    for k, t in start.items():
        w, ok = choose_best(hits, t, fixed, high if k.startswith("strict_") else target, hits[:, f])
        valid[k] = w, ok
        for i, name in [(-1, "empty"), *enumerate(names)]:
            if i >= 0 and not fixed[i]:
                continue
            winners.append(
                dict(condition=k, method=name, chosen=int(w[0] == i), draws=int((w[1:] == i).sum()))
            )
        check(sum(x["draws"] for x in winners if x["condition"] == k) == REPS)
    basic, cost, limits, comparisons = [], [], [], []
    ok = valid["warm"][1]
    for j, key in enumerate(names):
        record = data["hits"][:, j]
        delta = record.astype(int) - data["hits"][:, f]
        scores = record.sum((0, 1))
        actual = band("diff", (hits[:, j] - hits[:, f]) / 54)
        earlier = band("old", (hits[:, j] - target) / 54)
        confident = actual["diff_low"] >= -1 and earlier["old_low"] >= -1
        strong = band("strong", (hits[:, j] - high) / 54)
        basic.append(
            dict(
                method=key,
                primary=int(key == primary),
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
                strict=int(valid["strict_warm"][1][0, j]),
                **strong,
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
                **{k: (v.sum() if v.ndim == 1 else v[:, j].sum()) for k, v in extra.items()},
            )
        )
        for condition, t in start.items():
            w, accepted = valid[condition]
            stable = confident and (
                not condition.startswith("strict_") or strong["strong_low"] >= -1
            )
            ratio = compare(t, w, j, None)
            speed = band("ratio", ratio)
            passed = accepted[0, j] and w[0] >= 0 and ratio[0] >= 2
            reliable = passed and stable and speed["ratio_n"] == REPS and speed["ratio_low"] >= 2
            limits.append(
                dict(
                    method=key,
                    condition=condition,
                    control=names[w[0]] if w[0] >= 0 else None,
                    eligible=int(accepted[0, j]),
                    confidence=int(stable),
                    **speed,
                    sample=int(passed),
                    reliable=int(reliable),
                    joint_draws=int((accepted[1:, j] & (ratio[1:] >= 2)).sum()),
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
                        if not name.startswith("strict_")
                        for k, v in band(name, t[:, a] / t[:, j]).items()
                    },
                )
            )
    prep = draws @ (cold - warm)
    times = start["warm"]
    shares = reuse(names, times, prep, fixed, ok)
    writing = []
    for mode in MODES:
        j = next(i for i, k in enumerate(names) if k.startswith(mode + "."))
        past = names.index(PRIOR)
        delay = draws @ extra["encoding"][:, j]
        writing.append(
            dict(
                mode=mode,
                **band("encoding", delay),
                **band("setup", prep[:, j]),
                **band("speed", (draws @ extra["encoding"][:, past]) / delay),
                **band("ratio", prep[:, past] / prep[:, j]),
            )
        )
    return dict(
        reuse=shares,
        writers=writing,
        summary=basic,
        components=cost,
        limits=limits,
        comparisons=comparisons,
        winners=winners,
    )


def verify_purchases(plan, mode, rule, paid, work):
    """Check the ordered prefix and exact per-site cost, allowing different online stops."""
    prior = plan["initial"][:, mode]
    bill = plan["bill"][:, mode]
    check(paid.shape == bill.shape == prior.shape == work.shape[:-1])
    order = np.argsort(-prior, axis=2, kind="stable")
    status = np.take_along_axis(paid, order, axis=2)
    count = (status > 0).sum(axis=2)
    pos = np.arange(prior.shape[-1])[None, None, :]
    check(np.array_equal(status > 0, pos < count[:, :, None]))
    if rule.family == "second":
        phase = 1 + (pos >= rule.minimum)
    elif rule.family == "next":
        phase = 1 + np.maximum(0, pos + 1 - rule.minimum)
    else:
        phase = 1
    check(np.array_equal(status, np.where(pos < count[:, :, None], phase, 0)))
    check(np.array_equal(work[..., 0], np.where(paid > 0, bill, 0)))
    check(np.array_equal(work[..., 1], (paid > 0).astype(int)))


def origin(data, names, old):
    z = views("test")
    h = arrays(path("test"))["hits"]
    logs = []
    for j, key in enumerate(names):
        mode, rule = key.split(".")
        if mode == "dense":
            tag = key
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
            source = "full positions"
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
            verify_purchases(z, t, INDEX[rule], data["history"][:, j], data["work"][:, j])
        # Freshly batched half-precision joint calls can alter an adaptive stopping decision.
        # The same-batching dense services and every fixed prefix must still agree exactly.
        if mode == "dense" or INDEX[rule].family in ("fixed", "initial"):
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
                extra=int(np.maximum(reads - count, 0).sum()),
                fewer=int(np.maximum(count - reads, 0).sum()),
                old_tokens=tokens,
                tokens=data["work"][:, j, :, :, 0].sum(),
            )
        )
    return logs


def run(verify):
    if verify:
        check_seals("POOL-LIVE-REPORT")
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
