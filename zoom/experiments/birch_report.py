"""Separate the cost of each neural reader from the number of bought passages."""

import sys

import numpy as np

from src.birch import BASE, DEPTHS, METHODS
from src.birch_price import prior_work
from src.data import OUT, RESULTS
from src.grove import SOURCE
from src.guten import check
from src.guten_price import price_draws
from src.pool import METHODS as POOL
from src.sparse_budget import INDEX
from src.sparse_frontier import Hull
from src.velocity_store import check_seals

from .birch_grade import path, views
from .birch_select import budget, choices, cost
from .common import write
from .defer_prices import verify_lp
from .defer_report import band, div
from .defer_views import grade, select
from .grove_report import source as earlier_systems
from .grove_report import text
from .pool_grade import path as old_path
from .pool_grade import views as old_views
from .radial_changes import compare
from .reader_replay import records
from .veto_views import arrays

SEED = 201243
N = 5400
RULES = ("next_1_8_6", "second_1_8_5")


def prior():
    check_seals(
        "GROVE-REPORT",
        "GROVE-REPORT-CODE",
        "RADIAL-OBSERVATIONS",
        "SPARSE-OBSERVATIONS",
        "POOL-OBSERVATIONS",
        "POOL-TEST-HITS",
    )
    reference = arrays(OUT / "guten-test-orders.npz")["bill"]
    check(reference.shape == (60, 30, 32, 2) and (reference[:, :, :, 1] == 1).all())
    for name in ("sparse", "radial", "pool"):
        table = records(name + "_capture")
        check(
            len(table) == 100 and all(r["split"] == "0" and r["pairs"] == r["calls"] for r in table)
        )
    names, fixed, _, _, h, t, s, n, raw = earlier_systems()
    idx = [names.index(a) for a in fixed]
    work = prior_work(fixed, t[:, :, idx])
    check(len(idx) == 989)
    tables = {}
    for j, key in enumerate(fixed):
        i = idx[j]
        tables[key] = (h[:, :, i], t[:, :, i], work[:, :, j], s[:, :, i], n[:, :, i])
    data = old_views("test")
    j = POOL.index(SOURCE)
    b = budget(data, j)
    price = cost(b, data["bill"][:, j], BASE)
    for name in RULES:
        key = (SOURCE, name)
        i = names.index(key)
        k, r, c = b.trace(INDEX[name])
        for x, y in ((k, n), (c, t), (r, s)):
            check(np.array_equal(x.reshape(60, 30), y[:, :, i]))
        payment = price[np.arange(len(k)), k].reshape(60, 30)
        tables[key] = (h[:, :, i], t[:, :, i], payment, s[:, :, i], n[:, :, i])
    return tables, fixed, raw, data


def source():
    check_seals(
        "BIRCH-REPORT-CODE",
        "BIRCH-PLAN",
        "BIRCH-VIEWS-PLAN",
        "BIRCH-CAPTURE",
        "BIRCH-CODE",
        "BIRCH-CHOICE",
        "BIRCH-TEST-HITS",
        "BIRCH-GRADE-CODE",
        "BIRCH-SELECT-CODE",
        "DEFER-PRICES-CODE",
    )
    data = views("test")
    truth = arrays(path("test"))["hits"]
    check(truth.shape == data["starts"].shape and truth.dtype == bool)
    tables, other, raw, earlier = prior()
    j = POOL.index(SOURCE)
    # A new teacher pass changed the batches. Compare all prefixes to the old pass.
    check(all(np.array_equal(earlier[k][:, j], data[k][:, 0]) for k in ("initial", "bill")))
    old = arrays(old_path("test"))["hits"][:, j]
    moves = []
    for i in range(33):
        a, b = truth[:, 0, :, i], old[:, :, i]
        x = data["starts"][:, 0, :, i]
        y = earlier["starts"][:, j, :, i]
        check((x[a != b] != y[a != b]).all())
        moves.append(
            dict(
                reads=i,
                delivered=x.size,
                moved=int((x != y).sum()),
                affected=int((x != y).any(2).sum()),
                hits=int(a.sum()),
                prior=int(b.sum()),
                corrected=int((a & ~b).sum()),
                spoiled=int((b & ~a).sum()),
            )
        )
    check(moves[0]["moved"] == 0)
    frozen, primary = choices()
    fixed = []
    chosen = set()
    fresh = {}
    for j, key in enumerate(METHODS):
        b = budget(data, j)
        w = cost(b, data["bill"][:, j], key)
        marks = truth[:, j].reshape(-1, 33, 3)
        check(len(marks) == 1800)
        # Compare with identical policies for teacher and both students at each depth.
        paired = []
        for d in DEPTHS:
            pair = ["plain" + str(d), "dynamics" + str(d)]
            if key in pair:
                paired.extend(frozen[pair[1 - pair.index(key)]])
        plans = dict.fromkeys(
            [*[f"fixed{i}" for i in range(33)], *frozen[key], *RULES, primary[1], *paired]
        )
        for setting in plans:
            p = INDEX[setting]
            k, t, c = b.trace(p)
            a = (key, setting)
            if setting in frozen[key]:
                chosen.add(a)
            if p.family == "fixed":
                fixed.append(a)
            else:
                s = data["initial"][:, j].reshape(-1, 32)
                r = data["reply"][:, j].reshape(-1, 32)

                def buy(u, v, reply=r):
                    return reply[u, v]

                service = select(p, s, buy)
                grade(service, s, r, p)
                check(np.array_equal(k, service.counts) and np.array_equal(t, service.turns.max(1)))
            ix = np.arange(len(k)), k
            fresh[a] = (
                marks[ix].reshape(60, 30, 3),
                c.reshape(60, 30),
                w[ix].reshape(60, 30),
                t.reshape(60, 30),
                k.reshape(60, 30),
            )
        obs = [
            q for q in records("birch_capture_work") if q["mode"] == key and q["split"] == "test"
        ]
        check(
            len(obs) == 60
            and np.array_equal(w[:, -1].reshape(60, 30).sum(1), [int(q["macs"]) for q in obs])
        )
    check(len(chosen) == 52 and len(fixed) == 429 and primary in chosen)
    check(not (set(fresh) & set(tables)))
    full = fresh | tables
    check(raw.sum() == 2736 and np.array_equal(raw, full["dense", "prior32"][0]))
    names = list(full)
    h, t, m, r, n = tuple(np.stack(v, axis=2) for v in zip(*full.values(), strict=True))
    check(
        (h[:, :, :, 1:] >= h[:, :, :, :-1]).all()
        and (m[t == 0] == 0).all()
        and (m[t > 0] > 0).all()
    )
    return names, fixed, other, chosen, primary, h, t, m, r, n, raw, moves


def matched(names, hits, draws, tokens, work, chosen, primary):
    out = []
    pairs = [
        (primary, (BASE, primary[1])),
        (primary, (SOURCE, RULES[0])),
        (primary, (SOURCE, RULES[1])),
    ]
    for depth in DEPTHS:
        a, b = f"dynamics{depth}", f"plain{depth}"
        conditions = sorted(
            {v for k, v in chosen if k in (a, b)} | set(RULES) | {f"fixed{j}" for j in range(1, 33)}
        )
        for rule in conditions:
            pairs.append(((a, rule), (b, rule)))
    for a, b in pairs:
        i, j = names.index(a), names.index(b)
        if a[1] == b[1] and a[1].startswith("fixed"):
            check((tokens[:, :, i] == tokens[:, :, j]).all())
            if a[0].startswith("dynamics") and b[0].startswith("plain"):
                check((work[:, :, i] == work[:, :, j]).all())
        for row in compare([a, b], a, hits[:, :, [i, j]], draws):
            if row["control"] != text(b):
                continue
            row.update(
                tokens=int(tokens[:, :, i].sum()),
                other_tokens=int(tokens[:, :, j].sum()),
                macs=int(work[:, :, i].sum()),
                other_macs=int(work[:, :, j].sum()),
            )
            out.append(row)
    return out


def speed(draws):
    times = records("birch_capture_work")
    models = {r["mode"]: r for r in records("birch_capture_models")}
    rows = []
    for key in METHODS:
        v = [r for r in times if r["mode"] == key and r["split"] == "test"]
        check(len(v) == 60)

        def price(field, items=v):
            return draws @ np.array([float(r[field]) for r in items])

        total, neural, multiply, issued = map(price, ("seconds", "model", "macs", "issued"))
        if key == BASE:
            ref = total, neural, multiply, issued
            books = [r["book"] for r in v]
        check([r["book"] for r in v] == books)
        row = dict(
            mode=key,
            calls=sum(int(r["pairs"]) for r in v),
            memory=int(models[key]["memory"]),
            tokens=int(price("tokens")[0]),
            padded=int(price("padded")[0]),
            macs=int(multiply[0]),
            issued=int(issued[0]),
            seconds=total[0],
            model=neural[0],
            prepare=price("prepare")[0],
            other=price("other")[0],
        )
        for k, p, q in zip(
            ("speed", "device", "work", "shapes"),
            ref,
            (total, neural, multiply, issued),
            strict=True,
        ):
            row.update(band(k, div(p, q)))
        rows.append(row)
    return rows


def cost_floor(envelope, work, scores, goal):
    valid = scores >= goal[:, None]
    pure = np.where(valid, work, np.inf)
    winners = pure.argmin(1)
    price = pure.min(1)
    segment = envelope.pay(goal)
    ok = np.isfinite(price)
    check(np.array_equal(ok, np.isfinite(segment.value)))
    check((segment.value[ok] <= price[ok] + 0.1).all())
    if ok[0]:
        verify_lp(N - scores[0], -work[0] / 1e9, N - goal[0], -segment.value[0] / 1e9)
    return price, segment, np.where(ok, winners, -1)


def pricing(key, names, options, bill, hits, base, accounts, selected, primary):
    cols = [names.index(a) for a in options]
    labels = [text(a) for a in options]
    x = bill[:, cols]
    y = hits[:, cols]
    top = y.max(1)
    strongest = int(y[0].argmax())
    front = Hull(x, y)
    basic = base - 54
    strict = np.maximum(base, top) - 54
    pure, mix, who = cost_floor(front, x, y, basic)
    high, exact, other = cost_floor(front, x, y, strict)
    check(basic[0] == 2682)

    def label(i):
        return labels[i] if i >= 0 else None

    def quote(a, name, seg):
        v = seg.endpoint(labels, x, y)
        return dict(panel=key, mode=a[0], method=a[1], test=name, macs=v.pop("tokens"), **v)

    opt = [quote(("all", "all"), "floor", mix), quote(("all", "all"), "stricter", exact)]
    hist = []
    for j, k in enumerate(options):
        hist.append(
            dict(
                panel=key,
                mode=k[0],
                method=k[1],
                best=int(j == strongest),
                chosen=int(j == who[0]),
                stricter=int(j == other[0]),
                times=int((who[1:] == j).sum()),
                times_stricter=int((other[1:] == j).sum()),
                times_best=int((y[1:, j] == top[1:]).sum()),
            )
        )
    costs = []
    for j, a in enumerate(names):
        if a not in selected and a[1] not in (*RULES, primary[1]):
            continue
        if a[0] not in (*METHODS, SOURCE):
            continue
        paid = bill[:, j]
        score = hits[:, j]
        u = front.earn(paid)
        v = front.pay(score)
        verify_lp(x[0] / 1e9, y[0], paid[0] / 1e9, u.value[0])
        if np.isfinite(v.value[0]):
            verify_lp(N - y[0], -x[0] / 1e9, N - score[0], -v.value[0] / 1e9)
        opt.extend((quote(a, "same_work", u), quote(a, "same_evidence", v)))
        ratio = div(mix.value, paid)
        ratio2 = div(exact.value, paid)
        advantage = (score - u.value) / 54
        change = band("change", (score - base) / 54)
        peak = band("strongest", (score - top) / 54)
        gain = band("gain", advantage)
        reliable = (
            score[0] >= basic[0]
            and change["change_low"] >= -1
            and np.isfinite(ratio).all()
            and np.quantile(ratio[1:], 0.025) >= 2
        )
        robust = (
            reliable
            and score[0] >= strict[0]
            and peak["strongest_low"] >= -1
            and np.isfinite(ratio2).all()
            and gain["gain_low"] > 0
        )
        costs.append(
            dict(
                panel=key,
                **accounts[j],
                threshold=int(basic[0]),
                higher=int(strict[0]),
                best=label(strongest),
                best_hits=int(top[0]),
                cheapest=label(who[0]),
                lowest=int(pure[0]) if who[0] >= 0 else None,
                mixed=mix.value[0] if who[0] >= 0 else None,
                strict_pure=label(other[0]),
                strict_lowest=int(high[0]) if other[0] >= 0 else None,
                strict_mixed=exact.value[0] if other[0] >= 0 else None,
                passed=int(score[0] >= basic[0]),
                qualifies=int((score[1:] >= basic[1:]).sum()),
                strict=int(score[0] >= strict[0]),
                both=int((score[1:] >= strict[1:]).sum()),
                reliable=int(reliable),
                robust=int(robust),
                **change,
                **peak,
                **gain,
                **band("fixed_ratio", div(pure, paid)),
                **band("mix_ratio", ratio),
                **band("strict_ratio", ratio2),
                **band("equal", div(v.value, paid)),
            )
        )
    return costs, opt, hist


def evaluate():
    names, fixed, other, chosen, primary, h, t, m, r, n, raw, moves = source()
    draws = price_draws(SEED, 10000, 60)
    cut = draws @ raw.sum((1, 2))
    hits = draws @ h.sum((1, 3))
    work = draws @ m.sum(1)
    info = []
    new = set(fixed)
    allfixed = new | set(other)
    for j, a in enumerate(names):
        v = h[:, :, j]
        info.append(
            dict(
                mode=a[0],
                method=a[1],
                new=int(a[0] in METHODS),
                selected=int(a in chosen),
                primary=int(a == primary),
                fixed=int(a in allfixed),
                short=int(v[:, :, 0].sum()),
                mid=int(v[:, :, 1].sum()),
                long=int(v[:, :, 2].sum()),
                hits=int(hits[0, j]),
                gains=int((v & ~raw).sum()),
                losses=int((~v & raw).sum()),
                reads=int(n[:, :, j].sum()),
                rounds=int(r[:, :, j].sum()),
                tokens=int(t[:, :, j].sum()),
                macs=int(work[0, j]),
            )
        )
    rows = dict(prices=[], mixtures=[], winners=[])
    for panel, group in (("current", fixed), ("expanded", fixed + other)):
        for destination, data in zip(
            rows.values(),
            pricing(panel, names, group, work, hits, cut, info, chosen, primary),
            strict=True,
        ):
            destination.extend(data)
    return dict(
        summary=info,
        **rows,
        matched=matched(names, h, draws, t, m, chosen, primary),
        timing=speed(draws),
        changes=compare(names, primary, h, draws),
        shifts=moves,
    )


def main(verify):
    if verify:
        check_seals("BIRCH-REPORT")
    for k, data in evaluate().items():
        name = "birch_" + k
        if not verify:
            check(not (RESULTS / (name + ".csv")).exists())
            write(name, data)
        table = records(name)
        check(len(data) == len(table))
        for r, v in zip(data, table, strict=True):
            check(set(r) == set(v))
            for key, x in r.items():
                if x is None:
                    check(v[key] == "")
                elif isinstance(x, (float, np.floating)):
                    check(np.isclose(float(v[key]), x, rtol=1e-10, atol=1e-9))
                else:
                    check(v[key] == str(x))
        print("verified", name, len(data))


if __name__ == "__main__":
    check(sys.argv[1:] in (["export"], ["verify"]))
    main(sys.argv[1] == "verify")
