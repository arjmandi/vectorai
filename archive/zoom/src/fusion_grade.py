"""Independent charges for the first observation and later answers."""

from hashlib import sha256
from time import perf_counter

import numpy as np

from .beacon import require
from .beacon_field import SIZE, Benefit
from .chime import EXACT, solve
from .chime import live as clock_reader
from .chime_fit import NAMES, positions, truth
from .fusion import RESOLUTIONS, RULES, TARGETS, Decision, path
from .fusion_policy import GROUPS, execute, serve
from .prism_trial import SETTING, fixed
from .trail import Access, verify_trace

PRIMARY = "policy_winner_sum_paid_direct"
REFERENCES = {
    "lantern": ("fixed_15", "source_score_target"),
    "prism": ("winner_binary", "source_binary", "winner_15_128"),
    "chime": (
        "fixed_winner_full_direct",
        "fixed_source_full_direct",
        "source_now_paid_target",
        "source_weight_paid_target",
        "winner_full_target",
    ),
}
BASES = ("retrieval_0", "retrieval_1", "locator_1", "learned_1", "retrieval_8")


def controls():
    for name in NAMES:
        price, a, b = SETTING[name]
        for rule in RULES:
            for force in (False, True):
                for h in RESOLUTIONS if rule in TARGETS else ("direct",):
                    fee = "paid" if force else "single"
                    key = f"policy_{name}_{rule}_{fee}_{h}"
                    yield key, (name, rule, a, b, None if force else price, price, h)


def reference(key):
    if not key.startswith("policy_") or "_time_" not in key:
        return None
    _, target, _, start, level = key.split("_")
    return "fixed_" + target + "_now" + ("_paid" if start == "paid" else "") + "_" + level


def queue(chosen):
    decisions = [key for key, _ in controls()]
    decisions.extend(g.family + "_" + tag for tag, g in chosen)
    decisions.extend("optimal_" + g.family for tag, g in chosen if tag == "target")
    require(len(decisions) == 144 and len(set(decisions)) == 144, "Missing comparison")
    return [
        PRIMARY,
        *[k for k in decisions if k != PRIMARY],
        *(k for v in REFERENCES.values() for k in v),
        *BASES,
    ]


def receipts(panel, label, act, elapsed):
    mask = act.mask
    verify_trace(act.trace, mask)
    return dict(
        panel=panel,
        method=label,
        n=len(mask),
        reads=int(SIZE[mask].sum()),
        tokens=int(act.billed.sum()),
        paid=int((mask > 0).sum()),
        first_two=int((SIZE[mask] >= 2).sum()),
        third=int((SIZE[mask] >= 3).sum()),
        seconds=elapsed,
        mask_sha=sha256(mask.tobytes()).hexdigest(),
        order_sha=sha256(act.trace.astype("<u4").tobytes()).hexdigest(),
    )


def alternative(est, raw, view, g):
    """Offer the unrestricted earlier solution at identical first and continuation prices."""
    name, _, _ = GROUPS[g.family]
    p = getattr(est, name)
    field = est.field(name, g.late, g.hard)
    n = len(p)
    opening, fee = g.price()
    if opening is None:
        ids = np.arange(n)
    else:
        paid = solve(p, field, [fee], EXACT, True)
        ids = np.flatnonzero(paid.value[0] + fee - opening > field.fallback)
    trace = np.zeros(n, np.uint32)
    gate = Access(raw)
    if len(ids):
        selected = clock_reader(
            p[ids],
            Benefit(field.weights[ids], field.fallback[ids]),
            fee,
            EXACT,
            True,
            lambda i, j: gate(ids[i], j),
            lambda i, j, x: view.clock(name, "direct", ids[i], j, x),
        )
        trace[ids] = selected.trace
    act = Decision(gate.mask, trace, gate.receipts)
    verify_trace(act.trace, act.mask)
    gate.match(act)
    return act


def all_paid(y):
    n = len(y["question"])
    trace = np.full(n, 0x87654321, np.uint32)
    from .beacon import full_fees

    return Decision(np.full(n, 255, np.uint8), trace, full_fees(y).sum(1))


def commit(panel, est, view, raw, chosen):
    values = {}
    ledger = []

    def release(k, act, start):
        require(k not in values, "Repeated action")
        ledger.append(receipts(panel, k, act, perf_counter() - start))
        values[k] = act

    for key, args in controls():
        start = perf_counter()
        release(key, execute(est, raw, view, *args), start)
    for tag, g in chosen:
        start = perf_counter()
        _, act = serve(est, raw, view, g)
        release(g.family + "_" + tag, all_paid(view.y) if act is None else act, start)
        if tag == "target":
            start = perf_counter()
            other = all_paid(view.y) if act is None else alternative(est, raw, view, g)
            release("optimal_" + g.family, other, start)
    require(set(values) == set(queue(chosen)[:144]), "Wrong service choices")
    comparisons = []
    for key, act in values.items():
        if not key.startswith("policy_") or "_sum_" not in key:
            continue
        counterpart = key.replace("_sum_", "_time_")
        other = values[counterpart]
        require(
            np.array_equal(act.trace & 255, other.trace & 255),
            "Models differed before two observations",
        )
        changes = act.mask != other.mask
        require(
            np.all((SIZE[act.mask][changes] >= 2) & (SIZE[other.mask][changes] >= 2)),
            "Diverged before third purchase",
        )
        comparisons.append(
            dict(
                panel=panel,
                method=key,
                other=counterpart,
                n=len(changes),
                different=int(changes.sum()),
                earlier=int((SIZE[act.mask] < SIZE[other.mask]).sum()),
                later=int((SIZE[act.mask] > SIZE[other.mask]).sum()),
                difference=(SIZE[act.mask] - SIZE[other.mask]).mean(),
            )
        )
    return values, ledger, comparisons


def diagnostic(panel, est, view, raw, source):
    known = truth(view.y, raw, source)
    for name in NAMES:
        _, field = fixed(est, name)
        for h in RESOLUTIONS:
            q = view.chance(name, h, *positions(view.y), raw.reshape(-1, 7)).reshape(-1, 8)
            for key in RULES if h == "direct" else TARGETS:
                rank, _, _, _, estimate = path(getattr(est, name), field, q, key)
                events = np.take_along_axis(known[name], rank, axis=1)
                require(np.all(events.sum(1) <= 1), "Multiple true winners")
                remains = np.cumsum(events[:, ::-1], axis=1)[:, ::-1][:, 1:]
                for j in range(7):
                    y = remains[:, j]
                    f = estimate[:, j]
                    yield dict(
                        panel=panel,
                        target=name,
                        level=h,
                        rule=key,
                        bought=j + 1,
                        n=len(f),
                        event=int(y.sum()),
                        miss=int((events.sum(1) == 0).sum()),
                        forecast=f.mean(),
                        actual=y.mean(),
                        brier=np.square(f - y).mean(),
                        bias=(f - y).mean(),
                        confident=int((f <= 0.01).sum()),
                        missed=int(y[f <= 0.01].sum()),
                    )
