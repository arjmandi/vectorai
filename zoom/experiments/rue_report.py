"""Translate provably necessary work to required rates. No measured service is simulated here."""

import sys

import numpy as np

from src.guten import check
from src.rue import DIM, TICKS, UNIT, certificate, make, solve
from src.tulip import digest
from src.velocity_store import check_seals

from .common import write
from .rue_read import HOME, table

BASE = ("part1", "part2", "part3")
ALL = (*BASE, "pooled")
DRAWS = 10000
SEED = 905237


def row(rows, **key):
    (r,) = [v for v in rows if all(v[k] == q for k, q in key.items())]
    return r


def differences():
    groups = table("rue_articles")
    out = []
    for panel in ALL:
        cells = []
        rng = np.random.default_rng(SEED)
        for job in BASE:
            if panel not in (job, "pooled"):
                continue
            methods = []
            for method in ("proposal", "eight", "queue"):
                part = [v for v in groups if v["panel"] == job and v["method"] == method]
                check([int(t["article"]) for t in part] == list(range(len(part))))
                methods.append(
                    np.array(
                        [[float(r[k]) for k in ("n", "n", "n_late", "n_hard", *DIM)] for r in part]
                    )
                )
            block = np.stack(methods, axis=1)
            n = len(block)
            w = rng.multinomial(n, np.full(n, 1 / n), DRAWS + 1)
            w[0] = 1
            cells.append((w @ block.reshape(n, -1)).reshape(len(w), 3, 8))
        r = sum(cells)
        check((r[:, :, :4] > 0).all() and (r[:, :, :4] == r[:, :1, :4]).all())
        scores = r[:, :, 4:] * 100 / r[:, :, :4]
        for j, k in enumerate(DIM):
            for h, name in [(1, "eight"), (2, "queue")]:
                delta = scores[:, h, j] - scores[:, 0, j]
                a, b = np.quantile(delta[1:], (0.025, 0.975))
                out.append(
                    dict(
                        panel=panel,
                        metric=k,
                        n=int(r[0, 0, j]),
                        method=name,
                        proposal=scores[0, 0, j],
                        observed=scores[0, h, j],
                        gap=delta[0],
                        lo=a,
                        hi=b,
                        draws=DRAWS,
                        seed=SEED,
                    )
                )
    return out


def bounds():
    stored = []
    for job in BASE:
        r = row(table("rue_receipts"), panel=job)
        f = HOME / (job + ".npz")
        check(digest(f) == r["sha"])
        with np.load(f) as z:
            stored.append(dict(z))
    stored.append({k: np.concatenate([t[k] for t in stored]) for k in stored[0]})
    results = []
    for name, d in zip(ALL, stored, strict=True):
        n = len(d["f1"])
        for price in ("calls", "positions"):
            for service in ("perfect", "eight"):
                for tol in (0, 1):
                    p = make(d, tol, price, service)
                    r = solve(p)
                    results.append(
                        dict(
                            panel=name,
                            n=n,
                            price=price,
                            menu=service,
                            tolerance=tol,
                            unit=UNIT,
                            ticks=TICKS,
                            **r,
                        )
                    )
                    dual = certificate(p, [r["price_" + v] for v in DIM])
                    check(abs(float(dual) - r["certificate"]) < 1e-8)
                    print(name, price, service, tol, r["necessary"], r["steps"], flush=True)
    return results


def rates(outcome, limits):
    original = table("queue_timed_summary")
    criterion = table("queue_timed_choice")
    rows = []
    for entry in limits:
        panel = entry["panel"]
        q = row(original, panel=panel, method="queue")
        old = row(outcome, panel=panel, method="eight", metric="f1")
        paid = float(q["reading"])
        fixed = float(q["total"]) - paid
        calls = entry["price"] == "calls"
        price = paid / float(q["calls" if calls else "tokens"])
        n = int(entry["n"])
        critical = int(entry["necessary"])
        tol = int(entry["tolerance"])
        for contract in ("passed",) if tol else ("strict", "stress"):
            b = row(
                criterion, panel=panel, criterion="passed" if contract == "stress" else contract
            )
            allowed = float(b["other_seconds"]) / 2
            balance = allowed - fixed
            units = balance / price
            # At most one extra unit of F1 per corrected request. Retain the sign if
            # the entire strict service could fit without any proposal quality bound.
            floor = (
                max(0.0, float(old["observed"]) - tol - 100 * max(0, units) / n) if calls else ""
            )
            projected = price * critical
            rows.append(
                dict(
                    panel=panel,
                    price=entry["price"],
                    menu=entry["menu"],
                    tolerance=tol,
                    contract=contract,
                    comparison=b["competitor"],
                    n=n,
                    necessary=critical,
                    per_request=critical / n,
                    other=float(b["other_seconds"]),
                    target=allowed,
                    nonreader=fixed,
                    balance=balance,
                    seconds_per_unit=price,
                    affordable=units,
                    projected=projected,
                    required_ratio=projected / balance if balance > 0 else -1,
                    required_reduction=max(0, projected - balance),
                    proposal_floor=floor,
                    proposal=float(old["proposal"]),
                    excluded_at_price=int(projected > balance),
                )
            )
    return rows


def publish(k, rows, export):
    name = "rue_" + k
    if export:
        write(name, rows)
    for a, b in zip(table(name), rows, strict=True):
        check(a.keys() == b.keys())
        for col, v in b.items():
            check(
                a[col] == str(v)
                or (
                    isinstance(v, (float, np.floating))
                    and np.isclose(float(a[col]), v, rtol=1e-10, atol=1e-10)
                ),
                col,
            )


def main(mode):
    check(mode in ("export", "verify", "replay"))
    check_seals(
        "RUE-PLAN",
        "RUE-CORE",
        "RUE-INPUT-CODE",
        "RUE-INPUTS",
        "RUE-REPORT-CODE",
        "QUEUE-LIVE-REPORT",
    )
    observed = differences()
    if mode == "replay":
        check_seals("RUE-RESULTS")
        limits = table("rue_bounds")
    else:
        limits = bounds()
    summaries = rates(observed, limits)
    publish("differences", observed, mode == "export")
    publish("bounds", limits, mode == "export")
    publish("rates", summaries, mode == "export")
    print("verified", mode, len(observed), len(limits), len(summaries))


if __name__ == "__main__":
    main(sys.argv[1])
