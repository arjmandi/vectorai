"""Replay progressive exact evidence requests. No score available without a charge."""

import json
import sys
import time

import numpy as np

from src.boundaries import Ledger, minimum, order
from src.data import OUT
from src.flow import penalty
from src.read import LENGTH

from .common import Trial, write

POLICIES = ("dual", "dual_outer", "upper", "inside", "outside", "cheap", "wide")
DEPTHS = (1, 3, 5, 8)


def compare(tag, low, high, truth, cost, orders=(DEPTHS, (8, 3, 1, 5))):
    assert low.shape == high.shape == truth.shape == cost.shape
    assert np.issubdtype(cost.dtype, np.integer)
    rows = []
    tail = []
    for requested in orders:
        name = "-".join(map(str, requested))
        n = len(low)
        opt = np.zeros((n, len(requested)), "i8")
        tot = cost.sum(1)
        data = list(zip(low.tolist(), high.tolist(), truth.tolist(), cost.tolist(), strict=True))
        exact = []
        for i, (lo, u, s, c) in enumerate(data):
            ranked = order(s)
            exact.append([tuple(sorted(ranked[:k])) for k in requested])
            for t in range(len(requested)):
                opt[i, t] = minimum(lo, u, c, s, requested[: t + 1])[0]
        for method in (*POLICIES, "separate", "upper_separate"):
            vals = np.empty((n, len(requested), 4), dtype="i8")
            incorrect = 0
            start = time.perf_counter_ns()
            independent = method.endswith("separate")
            rule = ("upper" if method.startswith("upper") else "dual") if independent else method
            for i, (lo, u, s, c) in enumerate(data):
                ledger = Ledger(lo, u, c, rule)
                previous = paid = count = charges = 0
                for t, k in enumerate(requested):
                    if independent and t:
                        ledger = Ledger(lo, u, c, rule)
                    d = ledger.view(k, s.__getitem__)
                    incorrect += d.members != exact[i][t]
                    amount = paid + d.paid
                    vals[i, t] = (amount, count + d.reads, charges + d.dual, amount - previous)
                    previous = amount
                    if independent:
                        count += d.reads
                        paid = amount
                        charges += d.dual
            us = (time.perf_counter_ns() - start) / n / 1000
            a, b, d, z = np.moveaxis(vals, -1, 0)
            assert incorrect == 0 and (a >= opt).all() and (z >= 0).all()
            if method in ("dual", "dual_outer"):
                assert (a <= 2 * d).all() and (d <= opt).all()
            for t, k in enumerate(requested):
                ratio = np.where(opt[:, t] > 0, a[:, t] / np.maximum(opt[:, t], 1), 1)
                row = dict(
                    tag=tag,
                    order=name,
                    policy=method,
                    after=t + 1,
                    k=k,
                    n=n,
                    reads=b[:, t].mean(),
                    p95_reads=np.quantile(b[:, t], 0.95),
                    cost=a[:, t].mean(),
                    p95_cost=np.quantile(a[:, t], 0.95),
                    extra=z[:, t].mean(),
                    zero=(z[:, t] == 0).mean(),
                    offline=opt[:, t].mean(),
                    full=tot.mean(),
                    relative_full=a[:, t].sum() / tot.sum(),
                    relative_opt=a[:, t].sum() / max(1, opt[:, t].sum()),
                    p99_ratio=np.quantile(ratio, 0.99),
                    worst=ratio.max(),
                    incorrect=incorrect,
                    replay_total_us=us,
                )
                rows.append(row)
                if method == "dual" and requested == orders[0]:
                    print(
                        tag,
                        k,
                        row["reads"],
                        row["relative_full"],
                        row["relative_opt"],
                        row["worst"],
                        flush=True,
                    )
                if method in ("dual", "upper", "separate") and t + 1 == len(requested):
                    order_idx = np.argsort(-tot, kind="stable")
                    for label, idx in (
                        ("costliest", order_idx[: (n + 9) // 10]),
                        ("most_uncertain", np.argsort(-opt[:, t], kind="stable")[: (n + 9) // 10]),
                    ):
                        tail.append(
                            dict(
                                tag=tag,
                                order=name,
                                policy=method,
                                subset=label,
                                n=len(idx),
                                reads=b[idx, t].mean(),
                                cost=a[idx, t].mean(),
                                offline=opt[idx, t].mean(),
                                full=tot[idx].mean(),
                                relative_full=a[idx, t].sum() / tot[idx].sum(),
                            )
                        )
    return rows, tail


def single(part):
    t = Trial(part)
    cfg = json.loads((OUT / "bounded.json").read_text())["two-1.7"]
    data, tails, perf = [], [], []
    y = penalty(t.o, cfg["scale"], cfg["center"], cfg["null"])
    cost = t.o[:, :, LENGTH].astype(int)
    high = t.p.astype("d")
    for cap in (cfg["limit"], 4, 1):
        low = high - cap
        truth = high + np.clip(y, -cap, 0)
        name = f"clip{cap}"
        for tag, x in (("prior", high), ("unbounded", high + y), (name, truth)):
            if cap != cfg["limit"] and tag != name:
                continue
            idx = np.argsort(-x, axis=1, kind="stable")
            for k in DEPTHS:
                hit = np.take_along_axis(t.hit, idx[:, :k], axis=1).max(1)
                perf.append(
                    dict(
                        split=part,
                        policy=tag,
                        k=k,
                        n=len(hit),
                        recall=hit.mean(),
                        top_f1=t.f1[t.i, idx[:, 0]].mean(),
                        top_grounded=t.support[t.i, idx[:, 0]].mean(),
                    )
                )
        rows, tail = compare(
            name,
            low,
            high,
            truth,
            cost,
            orders=(DEPTHS, (8, 3, 1, 5)) if cap == cfg["limit"] else (DEPTHS,),
        )
        data.extend(rows)
        tails.extend(tail)
        write(f"ledger_{part}", data)
        write(f"ledger_{part}_tail", tails)
        write(f"ledger_{part}_retrieval", perf)


if __name__ == "__main__":
    for split in sys.argv[1:]:
        single(split)
