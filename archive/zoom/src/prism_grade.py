"""Replay decisions before opening any panel grades, with an independent binary solve."""

from hashlib import sha256
from time import perf_counter

import numpy as np

from .beacon import require
from .beacon_field import SIZE
from .lantern_stage import calculate
from .prism import CHECK, GRIDS, SIZES, combine, information_check
from .prism_trial import SETTING, diagnostics, fixed, refinement_record, service
from .trail import EXACT, Access, Result, history, sequential

PRIMARY = "winner_15_128"
MESHES = (*GRIDS, "adaptive")
CONTROL = ("fixed_2", "fixed_5", "fixed_15", "source_score_target", "source_force_target")
BASES = ("retrieval_0", "locator_1", "learned_1", "retrieval_8")


def experiments():
    return [
        *(f"{name}_{h}_{g}" for name in SETTING for h in SIZES for g in MESHES),
        *(name + "_binary" for name in SETTING),
    ]


def queue():
    return [PRIMARY, *(k for k in experiments() if k != PRIMARY), *CONTROL, *BASES]


def trace_reference(y, raw, law, field, price):
    gate = Access(raw)
    action = sequential(y, law, field, price, EXACT, False, gate)
    gate.match(action)
    h = history(action.trace)
    first = np.where(h[:, 0] == -1, 8, h[:, 0])
    out = Result(
        *(
            v[None]
            for v in (
                action.value,
                action.expected,
                action.reference,
                first,
                action.visits,
                action.mask,
                action.trace,
            )
        )
    )
    return out, action.billed


def contrast(panel, name, h, fine, bit, two):
    # The binary optimum can ignore detailed replies. So can the information
    # controller ignore opportunities to buy separately after the first read.
    base = np.maximum(two, bit.value[0])
    require(np.all(fine.upper >= base - CHECK), "Continuation upper value too low")
    return dict(
        panel=panel,
        target=name,
        symbols=h,
        n=len(base),
        binary=bit.value[0].mean(),
        two_stage=two.mean(),
        lower=fine.lower.mean(),
        upper=fine.upper.mean(),
        beyond_both=int((fine.lower > base + CHECK).sum()),
        below_binary=int((fine.lower < bit.value[0] - CHECK).sum()),
        below_two=int((fine.lower < two - CHECK).sum()),
        extra_binary=(fine.lower - bit.value[0]).mean(),
        extra_two=(fine.lower - two).mean(),
        order_changes=int((fine.first != bit.first[0]).sum()),
        purchase_changes=int((fine.mask != bit.mask[0]).sum()),
        reads_change=(SIZE[fine.mask] - SIZE[bit.mask[0]]).mean(),
    )


def study(panel, name, y, raw, field, laws, price, verbose=False):
    policies = {}
    detail, release, gains = [], [], []
    coarser = {}
    begin = perf_counter()
    binary, bill = trace_reference(y, raw, laws[name, 2], field, price)
    sec = perf_counter() - begin
    key = name + "_binary"
    policies[key] = (binary.mask[0], bill)
    truth = dict(
        panel=panel,
        method=key,
        n=binary.mask.shape[1],
        mean=binary.value.mean(),
        expected=binary.expected.mean(),
        reads=SIZE[binary.mask].mean(),
        visits=binary.visits.mean(),
        seconds=sec,
        mask_sha=sha256(binary.mask[0].tobytes()).hexdigest(),
        order_sha=sha256(binary.trace[0].astype("<u4").tobytes()).hexdigest(),
    )
    for h in SIZES:
        law = laws[name, h]
        two = calculate(law, field, [price])[0][0]
        results = []
        charges = []
        times = []
        for g in GRIDS:
            clock = perf_counter()
            d, paid = service(law, field, price, y, raw, (g,))
            times.append(perf_counter() - clock)
            results.append(d)
            charges.append(paid)
        combined = combine(results, price)
        bills = np.stack(charges)[combined.attempts - 1, np.arange(len(two))]
        gains.append(contrast(panel, name, h, results[-1], binary, two))
        runtime = {}
        for j, g in enumerate(MESHES):
            key = f"{name}_{h}_{g}"
            d = combined if g == "adaptive" else results[j]
            if h != 2:
                information_check(coarser[g], d)
            coarser[g] = d
            policies[key] = (d.mask, bills if g == "adaptive" else charges[j])
            runtime[g] = diagnostics(
                d,
                price,
                True,
                None if g == "adaptive" else times[j],
                results[-1],
                binary if h == 2 else None,
            )
            detail.append(dict(panel=panel, method=key, **runtime[g]))
        release.extend(refinement_record(panel, key, combined))
        if verbose:
            print(panel, name, h, int(runtime[128]["within"]), round(sum(times), 2), flush=True)
    return policies, truth, detail, release, gains


def commit(panel, est, y, raw, laws, verbose=False):
    purchases = {}
    exact, detail, refinements, contrasts = [], [], [], []
    for name in SETTING:
        price, field = fixed(est, name)
        p, control, d, counts, gains = study(panel, name, y, raw, field, laws, price, verbose)
        purchases.update(p)
        exact.append(control)
        detail.extend(d)
        refinements.extend(counts)
        contrasts.extend(gains)
    require(set(purchases) == set(experiments()), "Lost method")
    return purchases, (exact, detail, refinements, contrasts)


def check_bills(ledger, actions):
    for key, (mask, bill) in actions.items():
        numbers = ledger.choose(mask)
        require(
            np.array_equal(numbers["tokens"], bill) and np.all(numbers["reads"] == SIZE[mask]),
            "Hidden or uncharged read",
        )
        yield key, numbers, np.bincount(SIZE[mask], minlength=9)
