"""What the two conventional services alone imply about the speed target."""

import numpy as np

from .guten import check
from .lineage import METRICS, PANELS, POLICIES, SERVICE_SEED, best, by_article, timing

EXTRA = ("bound", "length")
NAMES = (*POLICIES, *EXTRA)
DIRECT = ("earlier", "eight")
SETS = {"all": POLICIES, "direct": ("queue", *DIRECT)}
FIELDS = ("setup", "delivery", "fast", "slow", "read", "other", "calls", "proposals")


def measurement(rows, indices):
    check(set(r["method"] for r in rows) == set(NAMES))
    t = timing(rows, indices)
    setup = {r["category"]: float(r["setup"]) for r in indices}
    results = []
    for j, key in enumerate(NAMES):
        group = [r for r in rows if r["method"] == key]
        check(group and all(int(r["n"]) == 10000 for r in group))
        kind = {"earlier": "single", "eight": "direct"}.get(key, "field")
        elapsed = np.array([float(r["elapsed"]) for r in group])
        read = np.array([float(r["reading"]) for r in group])
        check((elapsed > read).all() and (read > 0).all())
        if key in DIRECT:
            check(
                all(
                    float(x[k]) == 0
                    for x in group
                    for k in ("projection", "neighborhood", "proposal", "proposals")
                )
            )
        check(
            all(
                float(x["locator"]) == 0 if key == "eight" else float(x["locator"]) > 0
                for x in group
            )
        )
        if j < len(t):
            check(abs(t[j] - setup[kind] - elapsed.mean()) < 1.0e-7)
        results.append(
            [
                setup[kind],
                elapsed.mean(),
                elapsed.min(),
                elapsed.max(),
                read.mean(),
                (elapsed - read).mean(),
                np.mean([int(x["calls"]) for x in group]),
                np.mean([int(x["proposals"]) for x in group]),
            ]
        )
    return np.array(results)


def totals(rows, draws=10000):
    rng = np.random.default_rng(SERVICE_SEED)
    parts = {}
    for p in PANELS:
        a = by_article(rows, p)
        check(a[:, 0, 0].sum() == 10000)
        n = len(a)
        w = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), draws)])
        parts[p] = (w @ a.reshape(n, -1)).reshape(draws + 1, len(POLICIES), 8)
    return parts


def compare_time(x, y):
    # x is the trial, y the competing service. All prices are positive.
    check(len(x) == len(y) == len(FIELDS))
    a, b, u, v = x[:4]
    c, d, h, k = y[:4]
    check(0 < u <= b <= v and 0 < h <= d <= k and a > 0 and c > 0)
    ratio = (c + d) / (a + b)
    cap = max(c / a, d / b)
    check(ratio <= cap + 1e-12)
    return dict(
        observed=ratio,
        setup_ratio=c / a,
        delivery_ratio=d / b,
        repeat_ceiling=cap,
        after_one_block_ceiling=max(ratio, d / b),
        favorable=(c + k) / (a + u),
        favorable_repeat=max(c / a, k / u),
        free_initial=(c + d) / b,
        free_favorable=(c + k) / u,
        need_seconds=(c + d) / 2,
        further_cut=a + b - (c + d) / 2,
        read_limit=(c + d) / 2 - a - x[5],
    )


def decomposition(prices, actual, panel):
    for j, k in enumerate(NAMES):
        d = prices[j]
        r = actual[panel, k]
        check(abs(d[0] + d[1] - float(r["total"])) < 1e-8)
        for v, name in zip(
            (d[0], d[1], d[4], d[6], d[7]),
            ("setup", "elapsed", "reading", "calls", "proposals"),
            strict=True,
        ):
            check(abs(v - float(r[name])) < 1e-7, name)
        check(abs(d[4] + d[5] - d[1]) < 1e-7)
        yield dict(
            panel=panel,
            policy=k,
            **dict(zip(FIELDS, d, strict=True)),
            seconds=d[0] + d[1],
            **compare_time(prices[0], d),
        )


def differences(panel, p, valid):
    for key in ("earlier", "selective", "eight"):
        j = POLICIES.index(key)
        for i, k in enumerate(METRICS):
            mask = valid[:, :, i].all(axis=1)
            check(mask[0] and mask.sum() > 2000)
            x = p[mask, 0, i]
            y = p[mask, j, i]
            d = 100 * (x - y)
            low, high, wide_low, wide_high = np.quantile(
                d[1:], [0.025, 0.975, 0.025 / 4, 1 - 0.025 / 4]
            )
            yield dict(
                panel=panel,
                policy=key,
                metric=k,
                trial=100 * x[0],
                other=100 * y[0],
                gain=d[0],
                lo=low,
                hi=high,
                sim_lo=wide_low,
                sim_hi=wide_high,
                better=int(np.sum(d[1:] > 1e-10)),
                defined=len(d) - 1,
            )


def cases(panel, d, valid, prices, policy, n):
    for dims in (2, 4):
        ok = valid[:, :, :dims].all(axis=(1, 2))
        check(ok[0] and ok.sum() > 2000)
        for tol in (0.0, 0.01):
            for family, methods in SETS.items():
                ix = [POLICIES.index(k) for k in methods]
                data = d[ok, :, :dims][:, ix, :]
                amounts = prices[ix]
                times = amounts[:, 0] + amounts[:, 1]
                accept, winner, ratio = best(times, data, tol)
                sel = winner[0]
                alternatives = (data[0] + tol + 1e-12 >= data[0, -1]).all(axis=1)
                check(alternatives[-1] and np.array_equal(accept[:1], alternatives[:1]))
                status = accept & (ratio >= 2)
                out = np.zeros(len(ok), bool)
                out[ok] = status
                key = dims, tol, family
                policy[key, panel] = (ok, out)
                yield dict(
                    panel=panel,
                    pool=family,
                    measures=dims,
                    tolerance=tol,
                    n=n,
                    contenders=len(ix) - 1,
                    qualifying=int(alternatives[1:].sum()),
                    trial_qualifies=int(accept[0]),
                    seconds=times[0],
                    alternative=methods[sel],
                    other_seconds=times[sel],
                    target=times[sel] / 2,
                    speed_if_qualified=ratio[0] if accept[0] else "",
                    joint_observed=int(status[0]),
                    draws=len(ok) - 1,
                    defined=len(status) - 1,
                    quality=int(accept[1:].sum()),
                    selected_same=int((winner[1:] == sel).sum()),
                    joint=int(status[1:].sum()),
                    seed=SERVICE_SEED,
                )


def all_individual(policy):
    for dims, tol, family in sorted({k for k, _ in policy}):
        rows = [policy[(dims, tol, family), p] for p in PANELS]
        keep = np.logical_and.reduce([k for k, _ in rows])
        passed = np.logical_and.reduce([x for _, x in rows])
        check(keep[0] and not (passed & ~keep).any())
        yield dict(
            pool=family,
            measures=dims,
            tolerance=tol,
            observed=int(passed[0]),
            draws=len(keep) - 1,
            defined=int(keep[1:].sum()),
            joint=int(passed[1:].sum()),
        )


def audit(rows, pay, bills):
    check(tuple(pay) == PANELS)
    books = totals(rows)
    costs, effects, comparisons, policy = [], [], [], {}
    for panel in (*PANELS, "pooled"):
        use = PANELS if panel == "pooled" else [panel]
        cost = sum(pay[g] for g in use)
        block = sum(books[g] for g in use)
        n = int(block[0, 0, 0])
        check(n == 10000 * len(use))
        ready = block[:, :, :4] > 0
        ratio = block[:, :, 4:] / np.where(ready, block[:, :, :4], 1)
        for idx, key in enumerate(POLICIES):
            check(
                np.allclose(
                    ratio[0, idx],
                    [float(bills[panel, key][k]) for k in METRICS],
                    atol=1.0e-9,
                    rtol=0.0,
                )
            )
        costs.extend(decomposition(cost, bills, panel))
        effects.extend(differences(panel, ratio, ready))
        comparisons.extend(cases(panel, ratio, ready, cost, policy, n))
    return dict(clocks=costs, deltas=effects, menu=comparisons, joint=list(all_individual(policy)))
