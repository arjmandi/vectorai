"""Explore every budget on previously measured trajectories without buying new answers."""

import sys

import numpy as np

from src.data import RESULTS
from src.guten import check
from src.mango_stats import envelope
from src.sumac import MODES
from src.sumac_data import table
from src.switch import archive, publish
from src.switch_limit import (
    BITS,
    EPS,
    LIMIT,
    METRICS,
    SCALE,
    Runs,
    encode,
    larger,
    masks,
    mixture_slope,
    pointwise,
    schedule,
)
from src.switch_paths import TRIES, label
from src.velocity_store import check_seals

from .switch_paths import GATES, read, services

LOCKS = (
    *GATES,
    "SUNDEW-CHECK-PRICES",
    "SWITCH-PATHS-COVER",
    "SWITCH-PATHS-RESULTS",
    "SWITCH-LIMIT-PLAN",
    "SWITCH-LIMIT-CODE",
)


def totals(cluster, ans):
    out = np.zeros((48, ans.shape[1]))
    np.add.at(out, cluster, ans)
    return out


def observer(shared, draws, plans, docs, asks):
    from src import mango, quince
    from src.cashew_grade import select, value, words

    from .ash_grade import sets
    from .ash_read import population
    from .common import score

    data, ix = population("check")
    check(docs == list(data.docs) and asks == [data.queries[j] for j in ix])
    d = mango.reopen("check")
    q = quince.reopen("check")
    mask = sets(d["ids"] == data.labels[ix, None], q["opening"])
    check(np.array_equal(d["item"], ix) and np.array_equal(d["ids"], plans["solve", 0]["ids"]))
    counts = totals(
        draws.cluster, np.column_stack([np.ones((len(ix), 2)), mask["late"], mask["hard"]])
    )
    check(np.array_equal(draws.weight @ counts, shared["count"]))

    def read_at(z, e, k):
        _, where = select(z, e, np.minimum(k, e["depth"]))
        return value(words(where, docs), data, ix, mask, score)[:, :4]

    return read_at


def literal_check(e, table, draws, r, idx, values, observed):
    from src.guava import literal

    count = draws.weight[r, draws.cluster]
    path = literal(e["price"], e["depth"], count, draws.budget[r])
    check(
        [(i, k) for i, c, k in path] == list(zip(table.question[idx], table.step[idx], strict=True))
    )
    check(path == table.expanded(count, draws.budget[r]))
    sums = np.sum(count[:, None] * values[:, 0, :], axis=0)
    check(np.allclose(sums, observed[0], rtol=0, atol=1.0e-8))
    # Independent serial totals along every prefix in this draw.
    for j, (i, _, k) in enumerate(path):
        sums += values[i, k + 1] - values[i, k]
        check(np.max(abs(sums - observed[j + 1])) < 1.0e-8)


def capture(panel, whole, batch=64):
    from src.guava import Bursts
    from src.pecan import rates

    docs, asks, draws, plans, traces = services()
    count, reference, price = tuple(panel[k] for k in ("count", "reference", "price"))
    costs = draws.budget
    check(np.array_equal(costs, count[:, 0] * LIMIT // SCALE))
    read_at = observer(panel, draws, plans, docs, asks)
    start, slope = mixture_slope(panel["envelope"])
    out = {}
    for m in MODES:
        z = plans[m, 0]
        e = traces[m, 0]
        t = Bursts.make(e["price"], e["depth"])
        check(np.array_equal(draws.visit(rates(e["price"])), e["depth"]))
        check(np.array_equal(t.tally(len(asks), LIMIT), z["depth"]))
        vals = []
        for p in MODES:
            u = plans[p, 0]
            vals.append(np.stack([read_at(u, e, k) for k in range(e["depth"].max() + 1)], axis=1))
        buckets = {(j, b): [] for j in range(len(MODES)) for b in range(2)}
        witness = vals[MODES.index(m)]
        amt, outcome = pointwise(witness, z["depth"])
        original = witness[np.arange(len(amt)), z["depth"]]
        check(
            np.allclose(
                original.sum(0), whole[label("own", m, 0)][0, MODES.index(m)], rtol=0, atol=1e-8
            )
        )
        check((amt <= z["depth"]).all())
        out[m + "_per_question"] = totals(draws.cluster, np.column_stack([outcome, amt, amt > 0]))
        increments = [y[t.question, t.step + 1] - y[t.question, t.step] for y in vals]
        bases = [totals(draws.cluster, y[:, 0]) for y in vals]
        last = whole[label("own", m, 0)]
        for lo in range(0, len(count), batch):
            cut = slice(lo, lo + batch)
            bill = costs[cut]
            n = count[cut]
            w = draws.weight[cut].astype(int)
            ix = schedule(t, draws.cluster, w, bill)
            mix = start[cut, None] + np.arange(ix.shape[1] + 1) * slope[cut, None] / n[:, :1]
            for r in TRIES:
                if lo <= r < lo + len(w):
                    length = bill[r - lo] + 1
                    env = np.broadcast_to(panel["envelope"][r], (length, 9))
                    _, _, u = envelope(env, np.arange(length) / n[r - lo, 0])
                    check(np.max(abs(mix[r - lo, :length] - u)) < 1e-12)
            for j, y in enumerate(vals):
                sums = np.empty((len(w), ix.shape[1] + 1, 4))
                sums[:, 0] = w @ bases[j]
                sums[:, 1:] = increments[j][ix]
                np.cumsum(sums, axis=1, out=sums)
                final = sums[np.arange(len(w)), bill]
                check(np.allclose(final, last[cut, j], rtol=0, atol=1e-8))
                for r in TRIES:
                    if lo <= r < lo + len(w):
                        a = r - lo
                        literal_check(e, t, draws, r, ix[a, : bill[a]], y, sums[a])
                for b, tol in enumerate(EPS):
                    flags = masks(sums, n, reference[cut], price[cut, b], tol, mix)
                    buckets[j, b].append(encode(flags, bill))
            if lo // batch % 48 == 0:
                print("measured", m, lo, flush=True)
        for (j, b), blocks in buckets.items():
            name = f"{m}_{MODES[j]}_{b}_"
            for k, arrays in enumerate(zip(*blocks, strict=True)):
                x = np.concatenate(arrays)
                check(x.max() < 65535)
                out[name + str(k)] = x.astype("u2")
    out["weights"] = draws.weight.astype("u1")
    check(np.array_equal(out["weights"], draws.weight))
    return out


def witness(data, panel):
    out = []
    weights = data["weights"].astype(int)
    rng = np.random.default_rng(910977)
    w = rng.multinomial(48, np.full(48, 1 / 48), 10001)
    w[0] = 1
    check(np.array_equal(weights, w))
    n = panel["count"]
    for m in MODES:
        q = weights @ data[m + "_per_question"]
        y = q[:, :4] / n
        bill = q[:, 4]
        f = bill / n[:, 0]
        check((bill >= 0).all() and (bill <= 8 * n[:, 0]).all() and bill[0] <= LIMIT)
        target = envelope(panel["envelope"], f)[2]
        gain = y[:, 0] - target
        deficit = (panel["reference"] - y).max(1)
        for b, tol in enumerate(EPS):
            cheap = panel["price"][:, b] >= (2 - 1e-10) * f
            good = deficit <= tol + 1e-12
            pass_all = cheap & good & (gain > 1e-12)
            out.append(
                dict(
                    mode=m,
                    tolerance=tol,
                    calls=int(bill[0]),
                    paid_questions=int(q[0, 5]),
                    **dict(zip(METRICS, 100 * y[0], strict=True)),
                    gain=100 * gain[0],
                    max_deficit=100 * deficit[0],
                    observed=int(pass_all[0]),
                    quality=int(good[1:].sum()),
                    cheap=int(cheap[1:].sum()),
                    joint=int(pass_all[1:].sum()),
                    draws=len(n) - 1,
                )
            )
    return out


def compressed(data, panel, whole):
    results = []
    deficits = []
    frontier = []
    all_cases = []
    count = panel["count"]
    d = len(count) - 1
    n = count[:, 0].astype(int)
    bill = n * LIMIT // SCALE
    check(
        d == 10000 and n[0] == SCALE and (count > 0).all() and (bill > 0).all() and (bill < n).all()
    )
    old = table("switch_joint")
    certificate = read("sundew_check_certificate")
    check(np.array_equal(certificate["programs"][:, :2, 19], panel["price"]))
    check(np.array_equal(certificate["counts"], count))
    for b, tol in enumerate(EPS):
        union = np.zeros((4, len(n)), bool)
        same = np.zeros((4, len(n)), bool)
        price = panel["price"][:, b]
        for m in MODES:
            for j, p in enumerate(MODES):
                code = [data[f"{m}_{p}_{b}_{k}"] for k in range(3)]
                t = Runs.from_code(code, bill)
                y = whole[label("own", m, 0)][:, j]
                cap, extra, future, upper = larger(y, bill, count, panel["reference"], price, tol)
                over = cap >= (n * (LIMIT + 1) // SCALE)
                endpoint = t.raw[np.r_[t.offset[1:] - 1, len(t.raw) - 1]]
                check(np.array_equal((endpoint & 32) == 0, price >= (2.0 - 1e-10) * (bill / n)))
                if m == p:
                    (prior,) = [r for r in old if r["mode"] == m and float(r["tolerance"]) == tol]
                    check(
                        np.array_equal(
                            endpoint == 0, ((endpoint & 15) == 0) & ((endpoint & 48) == 0)
                        )
                    )
                    for k, sub in (("joint", 63), ("quality", 15), ("cheap", 32), ("positive", 16)):
                        check(int(prior[k]) == np.sum((endpoint[1:] & sub) == 0))
                    check(int(prior["joint_observed"]) == int(endpoint[0] == 0))
                fixed = t.totals(n)
                relaxed = t.totals(n, relax=True)
                check(fixed[-1] == (endpoint[1:] == 0).sum())
                check((fixed <= relaxed).all())
                obs = t.valid_intervals()
                meta = dict(bids=m, proposal=p, tolerance=tol)
                any_nominal = t.exists()
                easier = t.exists(True)
                status = np.stack([any_nominal, easier, easier | future, easier | upper])
                check((~any_nominal | easier).all() and (~upper | future).all())
                union |= status
                if m == p:
                    same |= status
                results.append(
                    dict(
                        **meta,
                        draws=d,
                        observed_cap=cap[0],
                        observed_extra=extra[0],
                        observed_larger=int(upper[0]),
                        observed_intervals=" ".join(f"{a}-{h}" for a, h in obs) or "none",
                        observed_pass=sum(h - a + 1 for a, h in obs),
                        last=int(fixed[-1]),
                        best_common_quota=int(fixed.argmax()),
                        best_common_draws=int(fixed.max()),
                        any_prefix=int(any_nominal[1:].sum()),
                        guarded=int(easier[1:].sum()),
                        future_price=int(future[1:].sum()),
                        future_repair=int(upper[1:].sum()),
                        max_fixed_anywhere=max(int(relaxed.max()), int(over[1:].sum())),
                        all_integers_price=int(status[2, 1:].sum()),
                        all_integers_repair=int(status[3, 1:].sum()),
                    )
                )
                for k, rule in enumerate(BITS):
                    ok = t.exists(skip=1 << k)
                    check((~any_nominal | ok).all())
                    deficits.append(
                        dict(
                            **meta,
                            omit=rule,
                            any_prefix=int(any_nominal[1:].sum()),
                            added=int((ok & ~any_nominal)[1:].sum()),
                            draws=d,
                        )
                    )
                for k, a in enumerate(fixed):
                    frontier.append(dict(**meta, quota=k, joint=a, guarded=relaxed[k], draws=d))
        for group, statuses in (("delivered", same), ("all", union)):
            for name, v in zip(
                ("any_prefix", "guarded", "any_price", "any_repair"), statuses, strict=True
            ):
                all_cases.append(
                    dict(
                        group=group,
                        tolerance=tol,
                        test=name,
                        original=int(v[0]),
                        passes=int(v[1:].sum()),
                        failures=int((~v[1:]).sum()),
                        draws=d,
                    )
                )
    return dict(
        scores=results,
        omissions=deficits,
        curves=frontier,
        limits=all_cases,
        witness=witness(data, panel),
    )


def run(stage, mode):
    check(stage in ("measure", "report") and mode in ("export", "verify"))
    check_seals(*LOCKS)
    public = read("cashew_draws")
    whole = read("switch_paths_draws")
    export = mode == "export"
    if stage == "measure":
        if not export:
            check_seals("SWITCH-LIMIT-RUNS")
        a = capture(public, whole, batch=64 if export else 85)
        archive("switch_limit_runs", a, export, RESULTS)
        print(mode, len(a))
        return
    check_seals("SWITCH-LIMIT-RUNS")
    if not export:
        check_seals("SWITCH-LIMIT-RESULTS")
    data = read("switch_limit_runs")
    for k, v in compressed(data, public, whole).items():
        publish("limit_" + k, v, export)
        print(k, mode, len(v))


if __name__ == "__main__":
    run(*sys.argv[1:])
