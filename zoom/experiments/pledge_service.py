"""Request and seal actions without consulting question-level reference scores."""

from time import perf_counter as clock

import numpy as np

from src.beacon import require, validate_paid, visible_only
from src.beacon_field import SIZE
from src.beacon_record import digest
from src.data import CACHE
from src.dividend_policy import PRIMARY as PREVIOUS
from src.overtake_trial import changes
from src.pledge import ALWAYS, CONTROL, KINDS, NAMES, PRIMARY, Continuation, Proposal, opportunity
from src.pledge_model import Prices
from src.velocity_store import check_seals
from src.verdict_policy import PANELS

from .common import write
from .dividend_data import inputs
from .dividend_estimate import models, setup
from .dividend_service import signal
from .nearby_stream import questions, streams
from .overtake_select import law
from .pledge_fit import HOME, schedule
from .reader_replay import records
from .verdict_service import capture

SETS = {"check": 3072, **PANELS}
FIELDS = ("n", "reads", "tokens", "mask_sha", "order_sha", "answer_sha", "calls", "quote_sha")


def context(panel, queries):
    if panel == "check":
        a, b = (CACHE / "checks" / f"check-{t}.npz" for t in ("input", "paid"))
        with np.load(a) as f, np.load(b) as g:
            y = visible_only(f)
            raw = validate_paid(y, g["replies"][:, :, -1, :7].astype(float))
        stamp = dict(input_sha=digest(a), paid_sha=digest(b))
    else:
        y, raw, stamp = capture(panel)
    words = streams(panel, y, queries)
    return y, raw, stamp, words, inputs(panel, y, words)


def forecasts():
    for k, item in zip(KINDS[:2], records("pledge_fit"), strict=True):
        require(
            item["method"] == k and item["sha"] == digest(HOME / (k + ".cbm")), "Changed forecast"
        )
    return Prices(models(), HOME)


def execute(panel, base, offer, view, raw, old, plans):
    responses = []
    ledger = []
    for key in NAMES:
        t = clock()
        use = plans[key]
        endpoint = view.quotes.access("equilibrium")
        risk = offer.observe(base, endpoint, use)
        service = Continuation(base, old.policy, offer.j, risk)
        result = service.execute(raw, endpoint)
        elapsed = clock() - t
        row = signal(panel, key, result, endpoint, elapsed)
        ledger.append(dict(**row, **changes(service, old.policy, result)))
        responses.append(result)
    if panel in PANELS:
        prior = next(
            r
            for r in records("dividend_actions")
            if r["panel"] == panel and r["method"] == PREVIOUS
        )
        actual = ledger[NAMES.index(CONTROL)]
        require(
            all(str(actual[k]) == prior[k] for k in FIELDS), "Did not reproduce earlier actions"
        )
    return responses, ledger


def structure(mask, trace, code, observed):
    i, j = NAMES.index(CONTROL), NAMES.index(ALWAYS)
    zero = mask[i] == 0
    require(
        mask.shape == trace.shape == code.shape == observed.shape
        and len(mask) == len(NAMES)
        and observed.dtype == bool
        and not observed[j].any()
        and mask[j].all()
        and (observed[i] | ~zero).all()
        and (observed[i] | ~observed).all(),
        "Bad opening schedule",
    )
    use = zero & observed
    for t in (mask, trace, code):
        require(np.array_equal(t, np.where(use, t[i], t[j])), "Changed behavior after purchase")
    require(
        np.array_equal(mask[NAMES.index("bound")], mask[i])
        and all(
            observed[NAMES.index(k + "_batched")].sum() == observed[NAMES.index(PRIMARY)].sum()
            for k in KINDS[1:]
        ),
        "Lost certification or matched count",
    )
    return zero, SIZE[mask[j]]


def diagnostic(panel, base, offer, view, values, interval, elapsed, zero):
    # Independent all-answer computation after every policy's observation trace is closed.
    i = np.arange(base.n)
    quote = view.quotes.access("equilibrium")(i, offer.j)
    x = base.context.inputs(i, offer.j, quote)
    real = offer.a + offer.b * base.forecasts["equilibrium"].predict(x, "hybrid")
    lo, hi = interval
    require(
        np.array_equal(real <= offer.threshold, zero)
        and (lo <= real + 1e-12).all()
        and (hi >= real - 1e-12).all(),
        "A hidden value violated its interval or altered a choice",
    )
    rows = []
    for k, pred in values.items():
        target = zero.astype(float) if k == "probability" else opportunity(real, offer.threshold)
        for group, select in (("all", np.ones(base.n, bool)), ("eligible", offer.available)):
            truth, estimate = target[select], pred[select]
            rows.append(
                dict(
                    panel=panel,
                    method=k,
                    group=group,
                    n=len(truth),
                    actual=truth.mean(),
                    prediction=estimate.mean(),
                    square=np.mean((estimate - truth) ** 2),
                    constant=truth.var(),
                    seconds=elapsed[k],
                )
            )
    cases = dict(
        panel=panel,
        n=base.n,
        available=int(offer.available.sum()),
        stopped=int(zero.sum()),
        extra=int(((lo > offer.threshold + 1e-10) & offer.available).sum()),
        floor=(real - lo).min(),
        ceiling=(hi - real).min(),
        mean_width=np.mean(hi - lo),
        seconds=elapsed["bound"],
    )
    return rows, cases


def main():
    check_seals(
        "PLEDGE-PLAN",
        "PLEDGE-FIT-CODE",
        "PLEDGE-FIT",
        "PLEDGE-SERVICE-CODE",
        "DIVIDEND-SELECT",
        "DIVIDEND-FIT",
        "DIVIDEND-SERVICE",
        "DIVIDEND-SERVICE-CODE",
        "FEATHER-QUOTE",
        "RESCUE-SERVICE",
    )
    prices, queries, prior, old = forecasts(), questions(), law(), schedule()
    services, actions, calibration, bounds = [], [], [], []
    for panel, n in SETS.items():
        t = clock()
        path = HOME / f"actions-{panel}.npz"
        require(not path.exists(), "Existing action log")
        y, raw, stamp, words, view = context(panel, queries)
        base = setup(panel, words, y, prior, prices.models)
        offer = Proposal.make(base, old)
        require(n == len(offer.x) == base.n, "Unexpected panel size")
        setup_done = clock()
        plans, values, interval, timing = prices.plan(offer)
        selection_done = clock()
        items, logs = execute(panel, base, offer, view, raw, old, plans)
        execution_done = clock()
        arrays = dict(
            mask=np.stack([a.act.mask for a in items]),
            trace=np.stack([a.act.trace for a in items]),
            code=np.stack([a.code for a in items]),
            observed=np.stack(list(plans.values())),
        )
        zero, _ = structure(**arrays)
        with path.open("xb") as f:
            np.savez_compressed(f, **arrays, rank=offer.j)
        extra, cases = diagnostic(panel, base, offer, view, values, interval, timing, zero)
        services.append(
            dict(
                panel=panel,
                n=n,
                methods=len(items),
                **stamp,
                action_sha=digest(path),
                setup=setup_done - t,
                plan=selection_done - setup_done,
                replay=execution_done - selection_done,
                total=clock() - t,
            )
        )
        actions.extend(logs)
        calibration.extend(extra)
        bounds.append(cases)
        print(
            panel,
            n,
            "initial",
            logs[NAMES.index(CONTROL)]["calls"],
            "new",
            logs[0]["calls"],
            "exact saved",
            cases["extra"],
            flush=True,
        )
    for k, items in (
        ("service", services),
        ("actions", actions),
        ("calibration", calibration),
        ("bounds", bounds),
    ):
        write("pledge_" + k, items)


if __name__ == "__main__":
    main()
