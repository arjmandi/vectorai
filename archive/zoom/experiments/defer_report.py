"""Public evidence lookup from sealed identical views and paired work comparisons."""

import sys

import numpy as np

from src.data import OUT, RESULTS
from src.guten import check
from src.guten_price import price_draws
from src.velocity_store import check_seals

from .common import write
from .defer_views import FILE, FIXED, REF, check_view, methods
from .reader_replay import records
from .veto_views import arrays


def band(name, v):
    ok = np.isfinite(v[1:])
    lo, hi = np.quantile(v[1:][ok], [0.025, 0.975]) if ok.any() else (None, None)
    return {
        name: v[0] if np.isfinite(v[0]) else None,
        name + "_low": lo,
        name + "_high": hi,
        name + "_n": int(ok.sum()),
    }


def gather(views, old):
    # Old grades were obtained by brute-force verification of the full text.
    marks = arrays(OUT / "guten-test-inspection-hits.npz")["hits"]
    ok = views["turn"] > 0
    count = ok.sum(-1)
    book, row = np.arange(60)[:, None, None], np.arange(30)[None, None, :]
    index = book, row, FIXED[count]
    check(np.array_equal(views["book"], old["book"]))
    for tag in ("starts", "gain"):
        check(np.array_equal(old[tag][index], views[tag]))
    h = marks[index].astype(int)
    target = marks[:, :, REF].astype(int)
    check(np.array_equal(h[:, -1], target))
    x = old["starts"][:, :, REF]
    moved = (views["starts"] != x[:, None]).any(-1)
    paid = old["charge"][index][..., 0]
    expense = old["bill"][:, None, :, :, 0] * ok
    check(np.array_equal(paid, expense.sum(-1)))
    old_cost = old["charge"][:, :, REF, 0]
    check(target.sum() == 2736 and old_cost.sum() == 1609839)
    check((h[:, :, :, 1:] >= h[:, :, :, :-1]).all())
    hit = h.sum(-1)
    delta = h - target[:, None]
    expanded = views["span"] > 0
    return dict(
        n=count,
        paid=paid,
        old=old_cost,
        success=hit,
        reference=target.sum(-1),
        hits=h,
        diff=delta,
        moved=moved,
        reply=(ok & expanded).sum(-1),
        syntax=(~ok & expanded).sum(-1),
        visits=expanded.sum(-1),
        steps=views["steps"],
        turns=views["turn"].max(-1),
        checks=views["span"].max(-1),
    )


def div(x, y):
    return np.divide(
        x,
        y,
        out=np.full_like(x, np.nan, dtype=float),
        where=(y > 0) & np.isfinite(x) & np.isfinite(y),
    )


def report(views, z):
    policies, primary = methods()
    names = [p.name for p in policies]
    draws = price_draws(201229, 10000, 60)
    original = draws @ z["old"].sum(-1)
    reference = draws @ z["reference"].sum(-1)
    cost = draws @ z["paid"].sum(-1)
    evidence = draws @ z["success"].sum(-1)
    good = evidence >= reference[:, None] - 54
    winners, books, totals = [], [], []
    eligible = good & np.asarray([p.family == "fixed" for p in policies])[None]
    for j, key in enumerate(names):
        accept = eligible.copy()
        accept[:, j] = False
        prices = np.where(accept, cost, np.inf)
        chosen = prices.argmin(1)
        cheapest = prices.min(1)
        valid = np.isfinite(cheapest)
        gap = evidence[:, j] - reference
        pre = original - 2 * cost[:, j]
        post = cheapest - 2 * cost[:, j]
        base = np.arange(len(draws)), chosen
        if key == primary:
            check(good[:, j].size == 10001)
        if policies[j].family != "fixed":
            for k, other in enumerate(names):
                n = int(((chosen[1:] == k) & valid[1:]).sum())
                if n:
                    winners.append(dict(method=key, other=other, count=n))
            winners.append(dict(method=key, other="empty", count=int((~valid[1:]).sum())))

        def col(name, idx=j):
            return z[name][:, idx]

        def sums(name, get=col):
            return int(get(name).sum())

        a = col("hits")
        delta = col("diff")
        r = col("n")
        ref = names[chosen[0]] if valid[0] else None
        row = dict(
            method=key,
            primary=int(key == primary),
            questions=r.size,
            reads=sums("n"),
            tokens=sums("paid"),
            p50=np.quantile(r, 0.5, method="inverted_cdf"),
            p95=np.quantile(r, 0.95, method="inverted_cdf"),
            maximum=r.max(),
            rounds=sums("turns"),
            expansions=sums("visits"),
            reply=sums("reply"),
            syntax=sums("syntax"),
            solves=sums("steps"),
            less=32 * r.size - sums("visits"),
            work_share=sums("visits") / (32 * r.size),
            steps=sums("checks"),
            moved=sums("moved"),
            short=a[:, :, 0].sum(),
            mid=a[:, :, 1].sum(),
            long=a[:, :, 2].sum(),
            hits=sums("success"),
            gained=np.maximum(delta, 0).sum(),
            lost=np.maximum(-delta, 0).sum(),
            rate=a.mean(),
            pass_hits=int(good[0, j]),
            pass_work=int(pre[0] >= 0),
            pass_fixed=int(valid[0] and post[0] >= 0),
            both_old=int(good[0, j] and pre[0] >= 0),
            both_fixed=int(good[0, j] and valid[0] and post[0] >= 0),
            pass_quality_draws=int(good[1:, j].sum()),
            pass_old_draws=int((good[1:, j] & (pre[1:] >= 0)).sum()),
            pass_fixed_draws=int((good[1:, j] & valid[1:] & (post[1:] >= 0)).sum()),
            fixed=ref,
            **band("delta_pp", gap / 54),
            **band("ratio", div(original, cost[:, j])),
            **band("fixed_ratio", div(cheapest, cost[:, j])),
            **band(
                "fixed_diff_pp", np.where(valid, (evidence[:, j] - evidence[base]) / 54, np.nan)
            ),
        )
        totals.append(row)
        for b, book in enumerate(views["book"]):
            books.append(
                dict(
                    method=key,
                    book=book,
                    requests=r.shape[1],
                    reads=r[b].sum(),
                    tokens=col("paid")[b].sum(),
                    old=z["old"][b].sum(),
                    reply=col("reply")[b].sum(),
                    syntax=col("syntax")[b].sum(),
                    solves=col("steps")[b].sum(),
                    rounds=col("turns")[b].sum(),
                    batch=col("turns")[b].max(),
                    shape=col("checks")[b].max(),
                    short=a[b, :, 0].sum(),
                    mid=a[b, :, 1].sum(),
                    long=a[b, :, 2].sum(),
                    hits=a[b].sum(),
                    ref=z["reference"][b].sum(),
                    moved=col("moved")[b].sum(),
                    gained=np.maximum(0, delta[b]).sum(),
                    lost=np.maximum(0, -delta[b]).sum(),
                )
            )
    return dict(summary=totals, books=books, winners=winners)


def run(verify):
    check_seals("DEFER-REPORT-CODE", "DEFER-VIEWS", "GUTEN-TEST-INSPECTION-HITS")
    if verify:
        check_seals("DEFER-REPORT")
    views = arrays(FILE)
    raw = gather(views, check_view())
    for name, rows in report(views, raw).items():
        tag = "defer_" + name
        if not verify:
            check(not (RESULTS / (tag + ".csv")).exists())
            write(tag, rows)
        check(
            records(tag)
            == [{k: "" if v is None else str(v) for k, v in row.items()} for row in rows]
        )
        print("verified", tag, len(rows))


if __name__ == "__main__":
    check(sys.argv[1:] in (["export"], ["verify"]))
    run(sys.argv[1] == "verify")
