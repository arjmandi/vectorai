"""Nested resolutions, with prices fixed independently of the test answers."""

import numpy as np

from src.cedar import (
    BASE,
    MAX,
    PRICES,
    RESOLUTIONS,
    SIGNALS,
    experiment,
    prefixes,
    settle,
    state,
    trace,
)
from src.guten import check
from src.guten_price import price_draws
from src.velocity_store import check_seals

from .cedar_select import causal, choices, dataset
from .defer_prices import ideal
from .defer_report import band, div

SEED = 201247


def radii():
    rows = []
    for signal in SIGNALS:
        for m in RESOLUTIONS:
            q, eps = experiment(signal, m)
            rows.append(
                dict(
                    signal=signal,
                    bins=m,
                    loss=eps,
                    upper=q.max(),
                    smallest=q.min(),
                    max_likelihood=(q[::-1] / q).max(),
                )
            )
    return rows


def certify(rule, steps):
    methods = (
        ("bound2", RESOLUTIONS[1:], False),
        ("bound8", RESOLUTIONS[3:], False),
        ("repeat", RESOLUTIONS[1:], True),
    )
    out = []
    hist = []
    for name, levels, heuristic in methods:
        total = np.zeros((60, 6), "i8")
        where = {m: [0, 0, 0] for m in levels}
        for active, k, ordered, action in steps:
            n = rule.horizon(k)
            x = state(ordered, k, rule.temperature, n)
            ans, depth, events = settle(x, rule.signal, rule.credit, rule.price, levels, heuristic)
            if not heuristic:
                check(np.array_equal(ans, action))
            difference = ans != action
            just_start = rule.family in ("step", "one") or (rule.family == "twice" and k == 0)
            changed = ((ans > 0) != (action > 0)) if just_start else difference
            for m in levels:
                at = depth == m
                where[m][0] += int(at.sum())
                where[m][1] += int(difference[at].sum())
                where[m][2] += int(events[at].sum())
            check(np.all(events == sum(n * j * (depth >= j) for j in levels)))
            a = np.column_stack(
                (
                    np.ones(len(active), "i8"),
                    depth,
                    events,
                    np.full(len(active), 128 * n),
                    difference,
                    changed,
                )
            )
            np.add.at(total, active // 30, a)
        count, layers, charged, baseline, moved, changed = total.sum(0).tolist()
        draws = price_draws(SEED, 10000, 60)
        check(
            sum(v[0] for v in where.values()) == count
            and sum(v[2] for v in where.values()) == charged
        )
        out.append(
            dict(
                method=rule.name,
                approach=name,
                decisions=count,
                mean_bins=layers / count,
                charged=charged,
                full=baseline,
                plans=moved,
                actions=changed,
                **band("ratio", div(draws @ total[:, 3], draws @ total[:, 2])),
            )
        )
        for m, (c, d, e) in where.items():
            hist.append(dict(method=rule.name, approach=name, bins=m, settled=c, wrong=d, events=e))
    return out, hist


def evaluate():
    check_seals("CEDAR-PRECISION-PLAN", "CEDAR-PRECISION-CODE", "CEDAR-CHOICE")
    s, t, b, hits, macs = dataset("test")
    selected, primary = choices()
    states = [x for _, x in prefixes(s, t)]
    rows = []
    settled = []
    levels = []
    allocations = {}
    for rule in selected:
        run = {}
        for m in RESOLUTIONS:
            steps = []

            def record(active, k, x, desired, events=steps):
                events.append((active, k, x, desired))

            n, r = causal(rule, s, t, b, m, record)
            table, rounds = trace(rule, states, m)
            j = PRICES.index(rule.price)
            check(np.array_equal(n, table[:, j]) and np.array_equal(r, rounds[:, j]))
            ix = np.arange(len(s)), n
            run[m] = (n, r, hits[ix], b.cost[ix], macs[ix])
            if m == 128:
                counts, depths = certify(rule, steps)
                settled.extend(counts)
                levels.extend(depths)
        base = run[BASE]
        full = run[128]
        allocations[rule.name] = base
        for m, (n, r, h, c, w) in run.items():
            a, d, z = h.sum(0)
            rows.append(
                dict(
                    method=rule.name,
                    primary=int(rule == primary),
                    bins=m,
                    short=a,
                    mid=d,
                    long=z,
                    hits=h.sum(),
                    skips=(n == 0).sum(),
                    reads=n.sum(),
                    rounds=r.sum(),
                    tokens=c.sum(),
                    macs=w.sum(),
                    changed=(n != base[0]).sum(),
                    gained=(h & ~base[2]).sum(),
                    lost=(~h & base[2]).sum(),
                    higher=(n != full[0]).sum(),
                    better=(h & ~full[2]).sum(),
                    worse=(~h & full[2]).sum(),
                )
            )
    result = dict(resolution=rows, precision=settled, levels=levels, radii=radii())
    return result, allocations, (s, t, b, hits, macs)


def oracle(marks, bill, primary):
    hits = marks.sum(-1)
    rows = []
    for maxlen in (MAX, 32):
        costs = ideal(hits[:, : maxlen + 1], bill[:, : maxlen + 1])
        cap = int(hits[:, : maxlen + 1].max(1).sum())
        check((costs[: cap + 1] < (1 << 55)).all() and (costs[cap + 1 :] == (1 << 55)).all())
        check(
            (np.diff(costs) >= 0).all()
            and int(np.count_nonzero(costs == 0)) == int(hits[:, 0].sum()) + 1
        )
        for tag, p in (("primary", primary), ("first", bill[:, 1].sum())):
            best = int(np.count_nonzero(costs <= p) - 1)
            rows.append(
                dict(
                    maximum=maxlen,
                    condition=tag,
                    tokens=p,
                    hits=best,
                    ceiling=cap,
                    ceil_tokens=costs[cap],
                    floor_tokens=costs[2682] if cap >= 2682 else None,
                    minimum=costs[best],
                    next_cost=costs[best + 1] if best < cap else None,
                )
            )
    return rows
