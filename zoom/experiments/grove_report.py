"""Exact allocation comparisons against every fixed prefix and its convex envelope."""

import sys

import numpy as np

from src.data import RESULTS
from src.grove import SOURCE
from src.grove_model import METHODS, PRIOR
from src.guten import check
from src.guten_price import price_draws
from src.sparse_budget import INDEX
from src.sparse_frontier import Hull
from src.velocity_store import check_seals

from .common import write
from .defer_prices import verify_lp
from .defer_report import band, div
from .defer_val import choices as earlier
from .defer_views import grade, select
from .grove_grade import path, views
from .grove_select import budget, choices
from .pool_report import source as earlier_systems
from .radial_changes import compare
from .reader_replay import records
from .veto_views import arrays

SEED = 201240
N = 5400


def source():
    check_seals(
        "GROVE-REPORT-CODE",
        "POOL-REPORT",
        "POOL-REPORT-CODE",
        "RADIAL-CHANGES-CODE",
        "GROVE-CHOICE",
        "GROVE-SELECT-CODE",
        "GROVE-GRADE-CODE",
        "GROVE-TEST-HITS",
        "GROVE-VIEWS-PLAN",
        "DEFER-VIEWS",
        "DEFER-CHOICE",
        "DEFER-PRICES-CODE",
        "GUTEN-TEST-ORDERS",
        "GUTEN-TEST-INSPECTION-HITS",
    )
    data = views("test")
    truth = arrays(path("test"))["hits"]
    check(truth.shape == data["starts"].shape and truth.dtype == bool)
    prev, baselines, _, _, found, used, steps, count, reference = earlier_systems()
    check(len(baselines) == 560 and found.shape == (60, 30, len(prev), 3))
    check(used.shape == steps.shape == count.shape == (60, 30, len(prev)))
    frozen, primary = choices()
    transfer = [p.name for p in earlier()[0]]
    hit, paid, rounds, reads = {}, {}, {}, {}
    selected = set()
    fixed = []
    for j, key in enumerate(METHODS):
        b = budget(data, j)
        marks = truth[:, j].reshape(-1, 33, 3)
        check(len(marks) == 1800)
        for setting in dict.fromkeys([*[f"fixed{i}" for i in range(33)], *frozen[key], *transfer]):
            p = INDEX[setting]
            k, t, c = b.trace(p)
            a = (key, setting)
            if setting in frozen[key]:
                selected.add(a)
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
            hit[a] = marks[np.arange(len(k)), k].reshape(60, 30, 3)
            paid[a] = c.reshape(60, 30)
            rounds[a] = t.reshape(60, 30)
            reads[a] = k.reshape(60, 30)
    for i, name in enumerate(prev):
        check(name not in hit)
        hit[name] = found[:, :, i]
        paid[name] = used[:, :, i]
        rounds[name] = steps[:, :, i]
        reads[name] = count[:, :, i]
    fixed.extend(baselines)
    check(primary in selected and len(selected) == 52 and len(fixed) == 989)
    check(set(paid) == set(hit) == set(reads) == set(rounds))
    check(reference.sum() == 2736 and np.array_equal(reference, hit["dense", "prior32"]))
    names = list(hit)

    def stack(items):
        return np.stack([items[a] for a in names], axis=2)

    return (
        names,
        fixed,
        selected,
        primary,
        stack(hit),
        stack(paid),
        stack(rounds),
        stack(reads),
        reference,
    )


def text(a):
    return ".".join(a)


def resolution(names, hits, draws, paid):
    out = []
    for rule in ("fixed0", PRIOR, "fixed32"):
        choices = [(k, rule) for k in (*METHODS, SOURCE)]
        ix = [names.index(a) for a in choices]
        for j, key in enumerate(choices):
            rows = compare(choices, key, hits[:, :, ix], draws)
            # Methods can spend different amounts even with a common stopping rule.
            for r in rows:
                t = names.index(tuple(r["control"].split(".")))
                r.update(tokens=int(paid[0, ix[j]]), other_tokens=int(paid[0, t]))
                if r["method"] != r["control"]:
                    out.append(r)
    check(len(out) == 3 * 14 * 13 * 4)
    return out


def evaluate():
    names, fixed, selected, primary, hits, bill, rounds, reads, raw = source()
    group = [names.index(a) for a in fixed]
    rng = price_draws(SEED, 10000, 60)
    cut = rng @ raw.sum((1, 2))
    t = rng @ bill.sum(1)
    h = rng @ hits.sum((1, 3))
    cost = t[:, group]
    credit = h[:, group]
    top = credit.max(1)
    threshold = cut - 54
    strict = np.maximum(cut, top) - 54
    check(threshold[0] == 2682 and (credit.max(1) >= strict).all())
    envelope = Hull(cost, credit)
    labels = list(map(text, fixed))

    def fixed_price(floor):
        expense = np.where(credit >= floor[:, None], cost, np.inf)
        who = expense.argmin(1)
        pure = expense.min(1)
        mix = envelope.pay(floor)
        check((mix.value <= pure + 1e-6).all())
        verify_lp(N - credit[0], -cost[0], N - floor[0], -mix.value[0])
        return pure, mix, who

    cheapest, mix, who = fixed_price(threshold)
    strong, best, more = fixed_price(strict)
    costs = []
    optima = []
    info = []
    hist = []
    best_fixed = int(credit[0].argmax())
    for method, seg in (("floor", mix), ("stricter", best)):
        optima.append(
            dict(mode="all", method="all", test=method, **seg.endpoint(labels, cost, credit))
        )
    for u, a in enumerate(fixed):
        hist.append(
            dict(
                mode=a[0],
                method=a[1],
                best=int(u == best_fixed),
                chosen=int(u == who[0]),
                stricter=int(u == more[0]),
                times=int((who[1:] == u).sum()),
                times_stricter=int((more[1:] == u).sum()),
                times_strongest=int((credit[1:].max(1) == credit[1:, u]).sum()),
            )
        )
    for j, a in enumerate(names):
        paid = t[:, j]
        score = h[:, j]
        item = hits[:, :, j]
        q = int(score[0])
        part = dict(
            mode=a[0],
            method=a[1],
            selected=int(a in selected),
            primary=int(a == primary),
            fixed=int(a in fixed),
            short=int(item[:, :, 0].sum()),
            mid=int(item[:, :, 1].sum()),
            long=int(item[:, :, 2].sum()),
            hits=q,
            passed=int(q >= threshold[0]),
            strict=int(q >= strict[0]),
            reads=int(reads[:, :, j].sum()),
            rounds=int(rounds[:, :, j].sum()),
            tokens=int(paid[0]),
        )
        base = band("change", (score - cut) / 54)
        peak = band("strongest", (score - top) / 54)
        info.append(
            dict(
                **part,
                gains=int((item & ~raw).sum()),
                losses=int((~item & raw).sum()),
                **base,
                **peak,
            )
        )
        if a in fixed and a not in selected:
            continue
        v = envelope.earn(paid)
        u = envelope.pay(score)
        verify_lp(cost[0], credit[0], paid[0], v.value[0])
        if np.isfinite(u.value[0]):
            verify_lp(N - credit[0], -cost[0], N - score[0], -u.value[0])
        for method, seg in (("same_input", v), ("same_evidence", u)):
            optima.append(
                dict(mode=a[0], method=a[1], test=method, **seg.endpoint(labels, cost, credit))
            )
        ratio = div(mix.value, paid)
        ratio2 = div(best.value, paid)
        gain = (score - v.value) / 54
        reliable = bool(
            (score[0] >= strict[0])
            and peak["strongest_low"] >= -1
            and base["change_low"] >= -1
            and np.isfinite(ratio2).all()
            and np.quantile(ratio2[1:], 0.025) >= 2
            and np.quantile(gain[1:], 0.025) > 0
        )
        costs.append(
            dict(
                **part,
                threshold=int(threshold[0]),
                higher=int(strict[0]),
                top=labels[best_fixed],
                best_hits=int(top[0]),
                cheapest=labels[who[0]],
                lowest=int(cheapest[0]),
                mixed=mix.value[0],
                strict_pure=labels[more[0]],
                strict_lowest=int(strong[0]),
                strict_mixed=best.value[0],
                qualifies=int((score[1:] >= threshold[1:]).sum()),
                both=int((score[1:] >= strict[1:]).sum()),
                reliable=int(reliable),
                **band("fixed_ratio", div(cheapest, paid)),
                **band("mix_ratio", ratio),
                **band("strict_ratio", ratio2),
                **band("gain", gain),
                **band("equal", div(u.value, paid)),
            )
        )
    return dict(
        summary=info,
        prices=costs,
        mixtures=optima,
        winners=hist,
        changes=compare(names, primary, hits, rng),
        resolution=resolution(names, hits, rng, t),
    )


def main(verify):
    if verify:
        check_seals("GROVE-REPORT")
    for k, data in evaluate().items():
        name = "grove_" + k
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
