"""Separate identical-output acceleration from adaptive value at matched quality."""

import sys

import numpy as np

from src.data import OUT, RESULTS
from src.grove import SOURCE
from src.guten import check
from src.guten_price import frontier, price_draws
from src.velocity_store import check_seals

from .common import write
from .defer_live_report import choose_best, compare
from .defer_prices import cheapest
from .defer_report import band
from .guten_live_report import COLUMNS, PAID
from .pool_live import ALL
from .reader_replay import records
from .spruce_live import ADAPT, BEFORE, PRIMARY, TABLE
from .spruce_live_grade import HITS, ledger
from .veto_views import arrays

SEED = 201242
REPS = 10000


def load():
    check_seals(
        "SPRUCE-LIVE-REPORT-CODE",
        "SPRUCE-LIVE-GRADES",
        "POOL-LIVE-REPORT",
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
    origin = []
    for j, key in enumerate(names):
        tag = SOURCE + "." + key.removeprefix(BEFORE)
        if tag in previous["methods"]:
            k = previous["methods"].tolist().index(tag)
            origin.append(
                dict(
                    method=key,
                    previous=tag,
                    **{s: int((v[:, j] != previous[s][:, k]).sum()) for s, v in data.items()},
                    hits=int((h[:, j] != prior[:, k]).sum()),
                )
            )
        if key in ADAPT:
            check(np.array_equal(h[:, j], h[:, names.index(BEFORE + key)]))
    check(original.sum() == 2736 and len(origin) >= 6)
    return names, h, bills, original, dense, origin


def control(names, draws, hits, bills, target, full):
    fixed = np.array([k.startswith("fixed") for k in names])
    options = [k for k in names if k.startswith("fixed")]
    times = draws @ bills["seconds"]
    base = np.maximum(target, full)
    high = np.maximum(base, hits[:, fixed].max(1))
    choices = []
    prices = []
    wins = []
    for condition, goal in (("original", base), ("strict", high)):
        w, ok = choose_best(hits, times, fixed, goal, full)
        for i, k in [(-1, "empty"), *enumerate(names)]:
            if i >= 0 and not fixed[i]:
                continue
            wins.append(
                dict(
                    condition=condition,
                    method=k,
                    chosen=int(w[0] == i),
                    draws=int((w[1:] == i).sum()),
                )
            )
        lower, left, right, p = cheapest(hits[:, fixed], times[:, fixed], goal - 54, 5400)
        for k in ADAPT:
            j = names.index(k)
            speed = compare(times, w, j, None)
            loss = band("change", (hits[:, j] - goal) / 54)
            ratio = band("ratio", speed)
            qualified = bool(ok[0, j])
            sample = qualified and w[0] >= 0 and speed[0] >= 2
            reliable = (
                sample
                and loss["change_low"] >= -1
                and ratio["ratio_n"] == len(draws) - 1
                and ratio["ratio_low"] >= 2
            )
            neural = draws @ bills["neural"][:, j]
            limit = np.where(w >= 0, times[np.arange(len(times)), w] / neural, np.nan)
            choices.append(
                dict(
                    condition=condition,
                    method=k,
                    control=names[w[0]] if w[0] >= 0 else "",
                    required=int(goal[0] - 54),
                    qualifies=int(qualified),
                    sample=int(sample),
                    reliable=int(reliable),
                    n_pass=int(ok[1:, j].sum()),
                    joint_draws=int((ok[1:, j] & (speed[1:] >= 2)).sum()),
                    **loss,
                    **ratio,
                    **band("ceiling", limit),
                )
            )
            prices.append(
                dict(
                    condition=condition,
                    method=k,
                    first=options[left[0]] if np.isfinite(lower[0]) else "",
                    second=options[right[0]] if np.isfinite(lower[0]) else "",
                    share=p[0] if np.isfinite(lower[0]) else None,
                    goal=int(goal[0] - 54),
                    seconds=times[0, j],
                    **band("required", lower),
                    **band("ratio", lower / times[:, j]),
                )
            )
    return dict(limits=choices, prices=prices, winners=wins)


def compare_time(names, draws, hits, bills):
    fixed = [j for j, k in enumerate(names) if k.startswith("fixed")]
    times = draws @ bills["seconds"]
    result = []
    for key in ADAPT:
        j = names.index(key)
        affordable = times[:, fixed].min(1) <= times[:, j]
        money = np.maximum(times[:, fixed].min(1), times[:, j])
        reward, a, b, p = frontier(times[:, fixed], hits[:, fixed], money)
        reward = np.where(affordable, reward, np.nan)
        cheaper, _, _, _ = cheapest(hits[:, fixed], times[:, fixed], hits[:, j], 5400)
        result.append(
            dict(
                method=key,
                seconds=times[0, j],
                hits=int(hits[0, j]),
                first=names[fixed[a[0]]] if affordable[0] else "",
                second=names[fixed[b[0]]] if affordable[0] else "",
                share=p[0] if affordable[0] else None,
                **band("mixed_hits", reward),
                **band("gain", (hits[:, j] - reward) / 54),
                **band("same_hits", cheaper),
                **band("ratio", cheaper / times[:, j]),
            )
        )
    return result


def summarize(names, h, bills, original, dense, draws):
    hits = draws @ h.sum((2, 3))
    old = draws @ original.sum((1, 2))
    full = draws @ dense.sum((1, 2))
    out = control(names, draws, hits, bills, old, full)
    out["mixtures"] = compare_time(names, draws, hits, bills)
    rows, components, work, timing = [], [], [], []
    for j, k in enumerate(names):
        a, b, c = h[:, j].sum((0, 1))
        z = bills["seconds"][:, j]
        rows.append(
            dict(
                method=k,
                primary=int(k == PRIMARY),
                short=a,
                mid=b,
                long=c,
                hits=int(a + b + c),
                qualifies=int(hits[0, j] >= max(old[0], full[0]) - 54),
                **band("old", (hits[:, j] - old) / 54),
                **band("full", (hits[:, j] - full) / 54),
                seconds=z.sum(),
                qps=1800 / z.sum(),
                **{s: int(bills[s][:, j].sum()) for s in (*PAID, "reply", "syntax", "waves")},
            )
        )
        components.append(
            dict(
                method=k,
                **{
                    s: v[:, j].sum()
                    for s, v in bills.items()
                    if s not in (*PAID, "reply", "syntax", "waves")
                },
            )
        )
        if k not in ADAPT:
            continue
        i = names.index(BEFORE + k)
        for s in (
            "seconds",
            "search",
            "rank",
            "resolve",
            "decide",
            "format",
            "host",
            "neural",
            "encode",
            "issue",
            "model",
        ):
            prior = draws @ bills[s][:, i]
            now = draws @ bills[s][:, j]
            timing.append(
                dict(
                    method=k,
                    part=s,
                    original=prior[0],
                    compiled=now[0],
                    saved=prior[0] - now[0],
                    improved=int((bills[s][:, j] < bills[s][:, i]).sum()),
                    **band("ratio", prior / now),
                )
            )
        for i, t in enumerate(names):
            if t == k or t.startswith(BEFORE):
                continue
            diff = h[:, j].astype(int) - h[:, i]
            work.append(
                dict(
                    method=k,
                    control=t,
                    gained=int((diff > 0).sum()),
                    lost=int((diff < 0).sum()),
                    **band("change", (hits[:, j] - hits[:, i]) / 54),
                    **band("ratio", (draws @ bills["seconds"][:, i]) / (draws @ z)),
                )
            )
    return dict(**out, summary=rows, components=components, matched=timing, comparisons=work)


def main(verify):
    if verify:
        check_seals("SPRUCE-LIVE-REPORT")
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
