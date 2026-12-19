"""Reprice an observed response against every mixture of two fixed ordering families."""

import sys

import numpy as np

from src.data import OUT, RESULTS
from src.defer import acquire, menu
from src.guten import check
from src.guten_acquire import MENU, STANDARD
from src.guten_price import frontier, price_draws
from src.velocity_store import check_seals

from .common import write
from .defer_report import band, div
from .defer_val import choices
from .defer_views import FILE, FIXED, REF, check_view
from .reader_replay import records
from .veto_views import arrays, save

TAB = "defer_prices_"
PAID = OUT / "defer-prices.npz"
NAMES = ("initial_1_4_9", "second_1_8_1", "next_1_4_6")
POOL = [MENU.index(name) for name in STANDARD]
SEED = 201232


def install():
    check_seals(
        "DEFER-CORE",
        "DEFER-CHOICE",
        "DEFER-VAL-CODE",
        "DEFER-REPORT-CODE",
        "DEFER-PRICES-CODE",
        "DEFER-PRICES-PLAN",
        "DEFER-VIEWS",
    )
    options = records("defer_validation")

    def key(r):
        return (
            int(r["tokens"]),
            -int(r["hits"]),
            *[int(r[k]) for k in ("rounds", "minimum", "maximum", "step")],
        )

    a = [
        min(
            [
                r
                for r in options
                if r["family"] == k and (int(r["ref"]) - int(r["hits"])) * 100 <= int(r["n"]) * 3
            ],
            key=key,
        )
        for k in ("initial", "second", "next")
    ]
    check(tuple(r["method"] for r in a) == NAMES and min(a, key=key) is a[1])
    idx = {k.name: k for k in menu()}
    return [idx[n] for n in NAMES] + choices()[0]


def decide(data, old, policies):
    s = data["initial"].reshape(-1, 32)
    t = data["reply"].reshape(-1, 32)
    n = len(s)
    check(n == 1800)

    def ask(i, j):
        return t[i, j]

    purchase = [acquire(p, s, ask) for p in policies]
    who = np.stack([r.counts for r in purchase], axis=1).reshape(60, 30, -1)
    addr = np.arange(60)[:, None, None], np.arange(30)[None, :, None], FIXED[who]
    turns = np.stack([r.turns for r in purchase], axis=1).reshape(60, 30, -1, 32)
    bill = old["charge"][addr][..., 0]
    check(np.array_equal(((turns > 0) * old["bill"][:, :, None, :, 0]).sum(-1), bill))
    check(np.array_equal(turns[:, :, 3:], data["turn"][:, :3].transpose(0, 2, 1, 3)))
    return dict(
        names=np.array([p.name for p in policies]),
        turns=turns.astype("i1"),
        bill=bill,
        count=who.astype("i1"),
        start=old["starts"][addr],
    )


def cheapest(hit, price, floor, total):
    """Minimize expense at given quality via reversal of the two axes."""
    valid = hit.max(axis=1) >= floor
    h, left, r, p = frontier(total - hit, -price, total - np.minimum(floor, hit.max(axis=1)))
    return np.where(valid, -h, np.nan), left, r, p


def ideal(items, price):
    """One deterministic action per request. Minimum tokens for at least each hit count."""
    check(
        items.shape == price.shape and items.ndim == 2 and (items >= 0).all() and (items <= 3).all()
    )
    check((price >= 0).all() and not price[:, 0].any())
    huge = 1 << 55
    out = np.array([0], "i8")
    n = 0
    for hit, paid in zip(items, price, strict=True):
        v = np.full(n + 4, huge, "i8")
        for score in np.unique(hit):
            cost = paid[hit == score].min()
            j = int(score)
            v[j : j + n + 1] = np.minimum(v[j : j + n + 1], out + cost)
        out = v
        n += 3
    return np.minimum.accumulate(out[::-1])[::-1]


def verify_lp(x, y, budget, result):
    from scipy.optimize import linprog

    r = linprog(
        -y,
        A_ub=x[None].astype(float),
        b_ub=[budget],
        A_eq=np.ones((1, len(x))),
        b_eq=[1.0],
        bounds=(0, None),
        method="highs",
    )
    check(r.success and np.isclose(-r.fun, result, rtol=1e-10, atol=1e-7))


def show(caption, method, solution, hits, cost):
    best, left, right, share = solution
    a, b = left[0], right[0]
    v = share[0]
    endpoint = np.isfinite(best[0])
    x = (1 - v) * cost[0, a] + v * cost[0, b]
    y = (1 - v) * hits[0, a] + v * hits[0, b]
    return dict(
        method=method,
        test=caption,
        available=int(endpoint),
        a=STANDARD[a] if endpoint else None,
        b=STANDARD[b] if endpoint else None,
        weight_b=v if endpoint else None,
        expected_hits=y if endpoint else None,
        expected_cost=x if endpoint else None,
    )


def measure(v, old, marks):
    w = price_draws(SEED, 10000, 60)
    cost0 = old["charge"][:, :, POOL, 0]
    score0 = marks[:, :, POOL].sum(-1)
    cost = w @ cost0.sum(axis=1)
    hit = w @ score0.sum(axis=1)
    raw = marks[np.arange(60)[:, None, None], np.arange(30)[None, :, None], FIXED[v["count"]]]
    credit = w @ raw.sum((1, 3))
    paid = w @ v["bill"].sum(1)
    reference = w @ marks[:, :, REF].sum((1, 2))
    floor = reference - 54
    check((hit.max(1) >= floor).all() and reference[0] == 2736)
    pure = np.where(hit >= floor[:, None], cost, np.inf)
    top = pure.argmin(1)
    pure_bill = pure.min(1)
    fair = cheapest(hit, cost, floor, 5400)
    verify_lp(5400 - hit[0], -cost[0], 5400 - floor[0], -fair[0][0])
    summary = []
    prices = [show("floor", "all", fair, hit, cost)]
    split = []
    for j, key in enumerate(v["names"]):
        income = credit[:, j]
        money = paid[:, j]
        higher = frontier(cost, hit, money)
        cheaper = cheapest(hit, cost, income, 5400)
        verify_lp(cost[0], hit[0], money[0], higher[0][0])
        if np.isfinite(cheaper[0][0]):
            verify_lp(5400 - hit[0], -cost[0], 5400 - income[0], -cheaper[0][0])
        prices.extend(
            [show("same_bill", key, higher, hit, cost), show("same_hits", key, cheaper, hit, cost)]
        )
        controls = income >= floor
        relative = div(fair[0], money)
        per = raw[:, :, j].sum((0, 1))
        summary.append(
            dict(
                method=key,
                primary=int(j == 1),
                reads=v["count"][:, :, j].sum(),
                tokens=money[0],
                hits=income[0],
                short=per[0],
                mid=per[1],
                long=per[2],
                qualified=int(controls[0]),
                threshold=floor[0],
                fixed=STANDARD[top[0]],
                best_bill=pure_bill[0],
                mixture=fair[0][0],
                two_pure=int(controls[0] and 2 * money[0] <= pure_bill[0]),
                two_mix=int(controls[0] and 2 * money[0] <= fair[0][0]),
                passed=controls[1:].sum(),
                joint_pass=(controls[1:] & (relative[1:] >= 2)).sum(),
                **band("delta_pp", (income - reference) / 54),
                **band("fixed_ratio", div(pure_bill, money)),
                **band("mix_ratio", relative),
                **band("equal_cost_pp", (income - higher[0]) / 54),
                **band("equal_hits_ratio", div(cheaper[0], money)),
            )
        )
        for k in range(33):
            take = v["count"][:, :, j] == k
            if take.any():
                split.append(
                    dict(
                        method=key,
                        k=k,
                        n=take.sum(),
                        price=v["bill"][:, :, j][take].sum(),
                        hits=raw[:, :, j][take].sum(),
                        first=marks[:, :, FIXED[1]][take].sum(),
                        full=marks[:, :, REF][take].sum(),
                    )
                )
    oracle = []
    for mode, index in (
        ("prior", [STANDARD.index(MENU[j]) for j in FIXED]),
        ("both", np.arange(len(POOL))),
    ):
        y = score0[:, :, index].reshape(1800, -1)
        p = cost0[:, :, index].reshape(1800, -1)
        dp = ideal(y, p)
        peak = int(y.max(1).sum())
        check(dp[peak] < (1 << 55) and (dp[peak + 1 :] == (1 << 55)).all())
        for q in sorted(
            {int(y[:, 0].sum()), int(floor[0]), int(reference[0]), peak, *map(int, credit[0])}
        ):
            oracle.append(dict(mode=mode, minimum_hits=q, tokens=int(dp[q]), best=peak))
    return dict(summary=summary, mixtures=prices, counts=split, ideal=oracle)


def run(stage):
    ps = install()
    data = arrays(FILE)
    old = check_view()
    if stage != "commit":
        check_seals("DEFER-PRICES-VIEWS")
    v = decide(data, old, ps)
    save(stage != "commit", PAID, v)
    if stage == "commit":
        print("orders", v["start"].shape)
        return
    check_seals("GUTEN-TEST-INSPECTION-HITS")
    if stage == "verify":
        check_seals("DEFER-PRICES")
    h = arrays(OUT / "guten-test-inspection-hits.npz")["hits"]
    for k, rows in measure(v, old, h).items():
        tag = TAB + k
        if stage == "export":
            check(not (RESULTS / (tag + ".csv")).exists())
            write(tag, rows)
        check(
            records(tag)
            == [
                {u: "" if value is None else str(value) for u, value in row.items()} for row in rows
            ]
        )
        print("verified", tag, len(rows))


if __name__ == "__main__":
    check(sys.argv[1:] in (["commit"], ["export"], ["verify"]))
    run(sys.argv[1])
