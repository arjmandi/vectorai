"""Transfer of fixed acquisition rules to two earlier, distinct response archives."""

from time import perf_counter

import numpy as np

from .beacon import full_fees, require
from .beacon_field import POWERS, SIZE, buy_count, ordered
from .beacon_search import STATIC
from .beacon_stats import METRICS, benchmark, totals, transforms
from .chime_policy import reader
from .fusion import Decision
from .fusion_grade import receipts
from .fusion_policy import serve
from .snell_data import Inputs
from .snell_policy import execute
from .trail import Access, verify_trace

PANELS = {"test": 10570, "adv": 3000}
MAIN = "source_time_paid_target"
FUSION = (MAIN, "winner_sum_split_target")
DIRECT = "policy_winner_sum_paid_direct"
CHIME = ("fixed_winner_full_direct", "source_now_paid_target")
SINGLE = (
    "option_protect_single_target",
    "option_protect_single_at100",
    "option_protect_single_safe100",
    "current_single_target",
    "current_split_target",
)
BALANCE = (
    "reserve_log_protect_single_target",
    "reserve_log_protect_single_at100",
    "reserve_log_protect_single_safe100",
    "reserve_current_single_target",
    "reserve_current_split_target",
    "reserve_log_teacher_single_target",
    "reserve_divide_teacher_single_target",
)
DEPTH = tuple(f"{k}_{j}" for k in STATIC for j in range(9))
ORDER = (*FUSION, DIRECT, *CHIME, *SINGLE, *BALANCE, *DEPTH)
EXTRA = ("intervals", "envelope", "paired", "decision")


def predetermined(raw, order, k):
    n = len(order)
    i = np.arange(n)
    gate = Access(raw)
    trace = np.zeros(n, np.uint32)
    billed = np.zeros(n)
    for step in range(k):
        j = order[:, step]
        trace |= (j.astype(np.uint32) + 1) << (4 * step)
        billed += gate(i, j)[:, 6]
    act = Decision(POWERS[order[:, :k]].sum(1).astype(np.uint8), trace, billed)
    gate.match(act)
    return act


def commit(panel, y, raw, est, view, rum, clock, direct, snell, reserve):
    from .fusion_policy import execute as one

    inputs = Inputs(y)
    values = {}
    log = []

    def add(key, act, t):
        log.append(receipts(panel, key, act, perf_counter() - t))
        require(key not in values, "Duplicate policy")
        values[key] = act

    for key in FUSION:
        before = perf_counter()
        _, action = serve(est, raw, view, rum[key])
        require(action is not None, "Unexpected original fallback")
        add(key, action, before)
    before = perf_counter()
    add(DIRECT, one(est, raw, view, *direct), before)
    for key in CHIME:
        before = perf_counter()
        _, action = reader(est, view, raw, clock[key])
        require(action is not None, "Missing clock")
        add(key, action, before)
    for collection, (policies, models) in ((SINGLE, snell), (BALANCE, reserve)):
        for key in collection:
            before = perf_counter()
            add(key, execute(inputs, raw, models, policies[key])[0], before)
    for label in STATIC:
        rank = ordered(y, est, label)
        for k in range(9):
            before = perf_counter()
            act = predetermined(raw, rank, k)
            require(np.array_equal(act.mask, buy_count(y, est, label, k)), "Changed depth")
            add(f"{label}_{k}", act, before)
    require(
        tuple(values) == ORDER and np.array_equal(values[MAIN].trace, values[CHIME[-1]].trace),
        "Wrong comparison queue or clock order",
    )
    for z in values.values():
        rank = verify_trace(z.trace, z.mask)
        paid = (z.mask[:, None] & POWERS) > 0
        require(
            np.array_equal((paid * full_fees(y)).sum(1), z.billed)
            and np.array_equal((rank >= 0).sum(1), SIZE[z.mask]),
            "Unpaid answer",
        )
    return values, log


def summarise(panel, key, ledger, act):
    z = ledger.choose(act.mask)
    require(np.array_equal(z["tokens"], act.billed), "Incorrect fee")
    rows = [dict(panel=panel, method=key, **t) for t in totals(ledger, z)]
    result = summary(rows)
    counts = np.bincount(SIZE[act.mask], minlength=9)
    q = ledger.flags
    result.update(
        panel=panel,
        method=key,
        n=ledger.n,
        hard_n=int(q[:, 3].sum()),
        late_n=int(q[:, 2].sum()),
        **{f"buy{j}": int(counts[j]) for j in range(9)},
    )
    return result, rows


def summary(rows):
    vals = transforms(rows, np.ones((1, len(rows))))
    return {k: float(v[0]) for k, v in vals.items()}


def report(articles, panels=PANELS, queue=ORDER):
    outputs = {k: [] for k in EXTRA}
    for panel in panels:
        entries = {k: [t for t in articles[k] if t["panel"] == panel] for k in queue}
        require(
            all(len(v) == len({t["article"] for t in v}) for v in entries.values()),
            "Duplicate group",
        )
        for key, rows in zip(EXTRA, benchmark(entries, queue), strict=True):
            outputs[key].extend(dict(panel=panel, **t) for t in rows)
    return outputs


def verify(articles, records, receipts, panels=PANELS, queue=ORDER):
    seen = set()
    expected = {(p, k) for k in queue for p in panels}
    logs = {(v["panel"], v["method"]): v for v in receipts}
    require(
        len(receipts) == len(expected) and set(logs) == expected and set(articles) == set(queue),
        "Missing measurements",
    )
    for r in records:
        panel, k = r["panel"], r["method"]
        index = panel, k
        a = [t for t in articles[k] if t["panel"] == panel]
        bill = logs[index]
        z = summary(a)
        counts = [int(r[f"buy{j}"]) for j in range(9)]
        reads = sum(i * t for i, t in enumerate(counts))
        require(
            index not in seen
            and int(r["n"]) == sum(counts) == sum(x["n"] for x in a) == panels[panel]
            and int(r["hard_n"]) == sum(t["n_hard"] for t in a)
            and int(r["late_n"]) == sum(t["n_late"] for t in a)
            and all(abs(float(r[name]) - z[name]) < 1e-10 for name in METRICS)
            and reads == int(bill["reads"]) == sum(t["reads"] for t in a)
            and sum(counts[1:]) == int(bill["paid"])
            and sum(counts[2:]) == int(bill["first_two"])
            and sum(counts[3:]) == int(bill["third"])
            and int(bill["tokens"]) == sum(t["tokens"] for t in a),
            "Inconsistent outcome or payment",
        )
        if k in DEPTH:
            require(counts[int(k[-1])] == panels[panel], "Changed depth")
        if k == MAIN:
            require(
                all(bill[q] == logs[panel, CHIME[-1]][q] for q in ("order_sha", "mask_sha")),
                "Earlier and current clocks disagree",
            )
        seen.add(index)
    require(seen == expected, "Incomplete transfer")
    return len(seen)
