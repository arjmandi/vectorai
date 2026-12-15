"""Price and agreement checks. Scaling uses independent controlled arrays, not new questions."""

from math import prod
from time import perf_counter

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.two_prefix import optimize

from .common import write


def law():
    rng = np.random.default_rng(116813)
    for n in (16, 256, 4096, 65536, 1_048_576):
        p = np.exp(-rng.exponential(1.0, size=n) / n)
        q = np.exp(-rng.exponential(0.5, size=n) / n)
        cost = rng.integers(1, 32, n)
        for tag, fee in (("wide", 0.0005 / n), ("main", 0.0125 / n), ("narrow", 0.05 / n)):
            times = []
            for _ in range(7):
                t0 = perf_counter()
                chosen = optimize(p, q, cost, fee, 6)
                times.append(perf_counter() - t0)
            before = np.exp(np.log(p).sum())
            after = np.exp(np.log(np.where(chosen, q, p)).sum())
            gain = after - before - fee * (cost[chosen].sum() + 6 * chosen.any())
            if gain < -1e-12:
                raise ArithmeticError("Empty action dominates")
            # Verify the optimal linearized policy, a necessary but insufficient condition.
            residual = after * (np.log(q) - np.log(p)) - fee * cost
            if chosen.any() and (
                residual[chosen].min() < -1e-12 or (residual[~chosen] > 1e-12).any()
            ):
                raise ArithmeticError("Inconsistent tangent")
            yield dict(
                n=n,
                kind=tag,
                price=fee,
                chosen=chosen.sum(),
                initial=before,
                final=after,
                utility_gain=gain,
                median=np.median(times),
                minimum=min(times),
                repetitions=len(times),
            )


def live(release):
    name = f"twowiki_live_{release}"
    records = pd.read_csv(RESULTS / f"{name}_blocks.csv")
    scores = pd.read_csv(RESULTS / f"{name}.csv").set_index("method")
    table = records.pivot(index=["block", "repeat"], columns="method", values="time")
    n = records.groupby(["method", "repeat"]).n.sum()
    if not (
        (n == 10000).all() and (records.different == 0).all() and np.isfinite(table).all().all()
    ):
        raise ArithmeticError("Invalid live replay")
    seconds = table.groupby("block").mean()
    slices = table.groupby("repeat").sum()
    setup = scores.with_load - scores.seconds
    np.testing.assert_allclose(seconds.sum(), scores.seconds.reindex(seconds.columns))
    rng = np.random.default_rng(116817)
    count = len(seconds)
    draws = rng.multinomial(count, [1 / count] * count, 5000)
    for ref in ("joint", "joint_low", "risk", "margin", "none", "learned"):
        for control in seconds.columns:
            if control == ref:
                continue
            for regime in ("warm", "load"):
                fee = setup if regime == "load" else setup * 0.0
                ratio = (draws @ seconds[control] + fee[control]) / (
                    draws @ seconds[ref] + fee[ref]
                )
                low, high = np.quantile(ratio, [0.025, 0.975])
                value = (seconds[control].sum() + fee[control]) / (seconds[ref].sum() + fee[ref])
                passes = (slices[control] + fee[control]) / (slices[ref] + fee[ref])
                yield dict(
                    release=release,
                    method=ref,
                    control=control,
                    start=regime,
                    ratio=value,
                    low=low,
                    high=high,
                    one=passes.iloc[0],
                    two=passes.iloc[1],
                )


def purchased(release):
    from .two_stats import population

    cases, rows = population(release)
    if "budget/rates" not in rows:
        raise KeyError([k for k in rows if k.startswith("budget/")])
    rates = rows["budget/rates"]
    costs = rows["budget/lines"]
    print(release, rates.shape, costs.shape, flush=True)
    total = 0
    disagreements = 0
    for i, size in enumerate(rows["budget/k"]):
        p, q = rates[i, :size].T
        base = 6 if not rows["budget/graph"][i] else 0
        fee = 0.00020 if release == "apr" else 0.00005
        choice = optimize(p, q, costs[i, :size] + 3, fee, base)
        paid = int(choice @ (costs[i, :size] + 3) + base * choice.any())
        ok = int(rows["work/joint/charges"][i]) == paid
        disagreements += int(not ok)
        total += int(paid)
        # Compare actual identities to literal small exhaustive search.
        pairs = rates[i, :size]
        best = (0, 0, 0)
        old = prod(p)
        for code in range(1, 1 << size):
            where = [(code >> j) & 1 for j in range(size)]
            charge = base + sum((3 + costs[i, j]) * a for j, a in enumerate(where))
            delta = prod(pairs[j, k] for j, k in enumerate(where)) - old
            best = max(best, (delta - fee * charge, -charge, -code))
        if -best[2] != sum(1 << int(j) for j in np.flatnonzero(choice)):
            raise ValueError("Different plan")
    if disagreements:
        raise ValueError("Invoice does not match")
    return dict(release=release, n=len(cases), total=total, mismatch=disagreements)


if __name__ == "__main__":
    write("twowiki_times", list(live("apr")) + list(live("dec")))
    write("twowiki_scale", list(law()))
    write("twowiki_prefix", [purchased(k) for k in ("apr", "dec")])
