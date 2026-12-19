"""Seal all purchases and displays without using evidence grades."""

import time
from collections import defaultdict

import numpy as np

from src.edge_data import digest
from src.role_grade import PRIMARY
from src.scatter import ORDER, PATIENCE, gauss, gradient, inputs, prices, solo
from src.scatter_fit import KINDS, Ledger, bins, initial
from src.scatter_policy import (
    ALLOWANCE,
    BASIC,
    BLOCK,
    DECISIONS,
    WIDTHS,
    Rule,
    allocate,
    begin,
    buy,
    continuous,
    forecast,
    prefix,
)
from src.vertex_study import verify

from .common import write
from .race_panel import display
from .scatter_fit import restore
from .scatter_panel import file, panels, table


def options():
    verify("SCATTER-CHOICES.sha256")
    rules = {r["kind"]: Rule.from_row(r) for r in table("interpret")}
    chosen = {int(r["depth"]): r["method"] for r in table("selected")}
    if (
        set(rules) != set(KINDS)
        or set(chosen) != set(ALLOWANCE)
        or not set(chosen.values()) <= set(BASIC)
    ):
        raise ValueError("Check model choices")
    return rules, chosen


def jobs(chosen):
    for k in KINDS:
        for d in WIDTHS:
            yield f"{k}_{d}", k, "prefix", d
    for name in DECISIONS:
        if name != "prefix":
            for d in ALLOWANCE:
                yield f"{name}_{d}", "bins", chosen[d] if name == "selected" else name, d


def rebuild(data, price, hidden, models, rule):
    ledger = Ledger(hidden)
    x, fixed, known = begin(data, price, ledger)
    return x, forecast(x, fixed, known, models, rule, data[PRIMARY])


def replay(data, price, z, models, rule, x, dist, method, depth):
    s, words = data[PRIMARY], data["words"]
    ledger = Ledger(z)
    ledger.pay(initial(s))
    budget = allocate(method, depth, s, words, price, dist, ledger)
    mask, seen = ledger.record()
    calls = ledger.receipts
    if not np.array_equal(np.sum(calls, axis=0), mask) or price[mask].sum() > budget:
        raise ArithmeticError("Incomplete receipt")
    if rule.kind == "continuous":
        a = continuous(x, mask, seen, models[1]["continuous"], rule, s)
    else:
        a = dist.logits(mask, seen)
    return mask, calls, a


def audit(b, data, price, z, models, rules, method, depth, result):
    paid, calls, scores = result
    censored = np.where(paid, z, np.nan)
    x, dist = rebuild(data, price, censored, models, rules["bins"])
    kind = "continuous" if method == "continuous" else "bins"
    name = "prefix" if method == "continuous" else method
    other = replay(data, price, censored, models, rules[kind], x, dist, name, depth)
    for left, right in zip(result, other, strict=True):
        np.testing.assert_array_equal(left, right)
    return dict(
        book=b,
        method=method,
        depth=depth,
        n=len(scores),
        calls=len(calls),
        visible=int(paid.sum()),
        hidden=int((~paid).sum()),
        different=0,
    )


def inspect(b, data, z, price, dist, calls):
    """Condition the second-stage check on the actual first-stage choices."""
    s, w = data[PRIMARY], data["words"]
    credit = int(price[prefix(s, 64)].sum())
    if len(calls) != 3:
        raise ValueError("Two purchase waves expected")
    for step in (1, 2):
        before = np.logical_or.reduce(calls[:step])
        amount = credit - int(price[before].sum())
        if step == 1:
            amount //= 2
        ledger = Ledger(z)
        ledger.pay(before)
        current = dist.revise(*ledger.record())
        time0 = time.perf_counter()
        quick = prices(w, current, dist, before)
        time1 = time.perf_counter()
        args = inputs(w, current, dist, before)
        x, weights = gauss(w.shape[1] // 2)
        value, g = gradient(*args, np.r_[0.0, x, 1.0])
        exact = np.einsum("ntm,t->nm", g[:, 1:-1], weights)
        time2 = time.perf_counter()
        truth = value[:, -1] - value[:, 0]
        gap = np.abs(exact.sum(1) - truth)
        if (
            gap.max() > 1e-8
            or exact.min() < -1e-9
            or (exact - solo(dist, w)).max() > 1e-9
            or not np.isfinite(g).all()
        ):
            raise ArithmeticError("Inspection field violates analytical limits")
        allow = (~before) & (w <= PATIENCE)
        a = buy(quick / price, allow, price, amount)
        e = buy(exact / price, allow, price, amount)
        np.testing.assert_array_equal(a, calls[step])
        error = np.abs(quick - exact)
        yield dict(
            book=b,
            step=step,
            n=len(price),
            sites=int(allow.sum()),
            nodes=ORDER,
            full_nodes=len(x),
            max_error=error.max(),
            error=error.sum(),
            gain=truth.sum(),
            conservation=gap.max(),
            actual=int(a.sum()),
            reference=int(e.sum()),
            shared=int((a & e).sum()),
            different=int((a != e).any(axis=1).sum()),
            actual_price=int(price[a].sum()),
            reference_price=int(price[e].sum()),
            budget=amount,
            seconds=time1 - time0,
            reference_seconds=time2 - time1,
        )


def reply_law(dist, answers, fixed):
    """This private replay diagnostic is never supplied to a policy."""
    i, j = np.nonzero(~fixed)
    actual = bins(answers[~fixed])
    p = dist.rho[i, j]
    likelihood = p[np.arange(len(i)), actual]
    return np.column_stack(
        (
            p.sum(0),
            np.bincount(actual, minlength=p.shape[1]),
            np.bincount(actual, weights=-np.log(likelihood), minlength=p.shape[1]),
        )
    )


def process(b, data, z, price, models, rules, chosen, audit_rows, tests, calibration):
    start = time.perf_counter()
    packed = defaultdict(list)
    forecast_time = 0.0
    purchases = 0
    values = []
    for a in range(0, len(z), BLOCK):
        j = slice(a, a + BLOCK)
        x0 = {k: v[j] for k, v in data.items()}
        w = x0["words"]
        t = time.perf_counter()
        x, dist = rebuild(x0, price[j], z[j], models, rules["bins"])
        forecast_time += time.perf_counter() - t
        for key, kind, name, d in jobs(chosen):
            result = replay(x0, price[j], z[j], models, rules[kind], x, dist, name, d)
            mask, calls, scores = result
            purchases += int(mask.sum())
            packed[key + "_paid"].append(np.packbits(mask, axis=1))
            cost = rules[kind].menu(scores, w)
            for mode in ("single", "nested"):
                shown = display(cost, w, mode)
                packed[key + "_" + mode].append(np.packbits(shown, axis=-1))
            if key == "update_64":
                packed["wave"].append(np.packbits(calls[1], axis=1))
            if a == 0:
                if key == "update_64":
                    tests.extend(inspect(b, x0, z[j], price[j], dist, calls))
                if key in (
                    "continuous_64",
                    "bins_64",
                    "selected_64",
                    "cheap_64",
                    "rank_64",
                    "score_64",
                    "prior_64",
                    "uncertainty_64",
                    "solo_64",
                    "integral_64",
                    "local_64",
                    "update_64",
                    "local_update_64",
                    "broken_64",
                ):
                    auditor = "continuous" if kind == "continuous" else name
                    audit_rows.append(
                        dict(
                            key=key,
                            **audit(b, x0, price[j], z[j], models, rules, auditor, d, result),
                        )
                    )
        values.append(reply_law(dist, z[j], initial(x0[PRIMARY])))
    for i, (predicted, actual, nll) in enumerate(np.sum(values, axis=0)):
        calibration.append(
            dict(book=b, level=i, predicted=predicted, observed=int(actual), loss=nll)
        )
    payload = {k: np.vstack(t) for k, t in packed.items()}
    for key in payload:
        if len(payload[key]) != len(z) or payload[key].shape[-1] != 64:
            raise ValueError("Missing or repeated decision")
    dest = file(b)
    scratch = dest.with_suffix(".stage.npz")
    np.savez_compressed(scratch, **payload)
    scratch.replace(dest)
    return dict(
        book=b,
        n=len(z),
        groups=len(values),
        policies=len(list(jobs(chosen))),
        billed=purchases,
        forecast=forecast_time,
        elapsed=time.perf_counter() - start,
        sha256=digest(dest),
    )


def main():
    for item in (
        "SCATTER-POLICY",
        "SCATTER-LEARN",
        "SCATTER-SELECT",
        "SCATTER-FINAL",
        "SCATTER-TEST",
    ):
        verify(item + ".sha256")
    rules, chosen = options()
    models = restore()
    decision = []
    checks = []
    tests = []
    calibration = []
    for b, data, z, price in panels("test"):
        entry = process(b, data, z, price, models, rules, chosen, checks, tests, calibration)
        decision.append(entry)
        print(b, len(z), len(checks), round(entry["elapsed"], 2), flush=True)
    for name, rows in (
        ("decisions", decision),
        ("audit", checks),
        ("precision", tests),
        ("calibration", calibration),
    ):
        write("scatter_" + name, rows)


if __name__ == "__main__":
    main()
