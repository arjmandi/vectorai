"""Route raw windows to the paid specialist. Only completed markers can reach the update."""

import numpy as np

from .clause_bert import Combine
from .marker_channel import binned, features, forecast, revise
from .marker_plan import Panel


def located(book, work):
    n = len(work)
    k = len(book.keys)
    lo = np.full((book.ptr[-1], k), n, "i")
    hi = np.zeros_like(lo)
    seen = np.zeros_like(lo)
    for t, r in enumerate(work):
        for _, marker in r.pack:
            if not book.ptr[r.doc] <= marker < book.ptr[r.doc + 1]:
                raise ArithmeticError("Marker outside document")
            lo[marker, r.topic] = min(t, lo[marker, r.topic])
            hi[marker, r.topic] = t + 1
            seen[marker, r.topic] += 1
    if np.any(hi - lo != seen) or np.any(seen == 0):
        raise ArithmeticError("Discontinuous window requirements")
    return dict(
        lower=lo,
        upper=hi,
        text=np.array([r.doc for r in work]),
        topic=np.array([r.topic for r in work]),
    )


def select(book, prep, model, spec, rule, divisor):
    profile = features(book, prep)
    panel = Panel.load(book, prep, np.arange(len(book)))
    base = spec["prior"]
    if rule == "all":
        wanted = np.ones(panel.work.n, bool)
        if spec["update"] == "binned":
            forecasts = forecast(profile, model)
        else:
            forecasts = {base: profile.first if base == "plain" else forecast(profile, model)[base]}
    else:
        forecasts = forecast(profile, model)
        _, wanted, _ = next(panel.offers(prep, forecasts, base, divisor, [rule]))
    return profile, forecasts, wanted, panel.work.ready(wanted)


def execute(book, work, prep, wanted, shown, net):
    if wanted.shape != (len(work),) or wanted.dtype != bool:
        raise ValueError("Check specialist requests")
    selected = [r for r, use in zip(work, wanted, strict=True) if use]
    result = Combine(len(book), book.ptr[-1], len(book.keys))
    for k in range(0, len(selected), 4):
        batch = selected[k : k + 4]
        result.add(batch, *net(batch))
    required = prep["upper"] - prep["lower"]
    if np.any(result.mass > required) or not np.array_equal(
        (result.mass == required).ravel(), shown
    ):
        raise ArithmeticError("An ineligible marker would be used")
    # Keep no premise-level predictions. Send the local scores only.
    v = np.divide(
        result.p, result.mass, out=np.full_like(result.p, np.nan), where=result.mass == required
    )
    return v.ravel()[shown], len(selected), sum(len(w.ids) for w in selected)


def recover(x, forecasts, model, spec, shown, signals):
    before = forecasts[spec["prior"]].copy()
    if not np.isfinite(signals).all() or len(signals) != shown.sum():
        raise ValueError("Expected one score per purchased marker")
    if spec["update"] == "continuous":
        after = revise(x.take(shown), model, signals)
    elif spec["update"] == "binned":
        after = binned(before[shown], forecasts["yes"][shown], forecasts["no"][shown], signals)
    else:
        raise ValueError("Unknown decision")
    before[shown] = after
    return before
