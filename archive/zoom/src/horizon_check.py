"""Verify records and reconstruct every service decision without consulting answer labels."""

from math import isclose

import numpy as np

from .folio_handles import commit, trial
from .horizon_menu import ALIASES, OPTIONS, roster
from .horizon_run import identify
from .horizon_store import observed
from .horizon_support import verify as support
from .match_run import drift
from .match_score import diagnostics, verify
from .velocity_apply import QWEN
from .velocity_trace import inspect
from .velocity_window import compare_row, replay


def unpack(ref, short):
    doc = trial(ref) if short else ref.open()
    req = ref.requests()
    if doc.prefix[:8] != req["free"]:
        raise ArithmeticError("Wrong saved header")
    tails = [v[:48] for v in req["tails"][:2]] if short else req["tails"]
    return doc, tails


def stored(x):
    methods = {k: v for k, v in x["writer"]["methods"].items() if k not in ALIASES}
    return diagnostics(dict(x, writer=dict(methods=methods)))


def measurement(a, b):
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 4 or not np.isfinite([a, b]).all():
        raise ValueError("Invalid reference comparison")
    return float(np.abs(a - b).max()), int((a.argmax(1) != b.argmax(1)).sum())


def verify_replay(calls, q, spec, gates, law, billed):
    expected, debit = replay(q, spec, gates, law)
    differences = [compare_row(r, v) for r, v in zip(calls, expected, strict=True)]
    peak = max(float(row[1]) for row in differences)
    score = max(float(row[2]) for row in differences)
    n = sum(int(row[0]) for row in differences)
    if n or max(peak, score) > 1e-7 or billed != debit or debit > spec.risk + 1e-13:
        raise ArithmeticError("Investigate failed transfer for " + spec.name)
    return dict(
        name=spec.name,
        article=q.number,
        n=len(calls),
        debit=debit,
        changed=n,
        logit=peak,
        score=score,
        mac=sum(row["mac"] for row in expected),
        exits=sum(row["stop"] < QWEN.layers for row in calls),
        depth=sum(row["stop"] for row in calls),
        decisions=sum(len(row["scores"]) for row in calls),
        skipped=sum(not row["scores"] for row in calls),
    )


def check(x, arrays, ref, models):
    short = x["short"]
    doc, tails = unpack(ref, short)
    writer = x["writer"]
    if (
        x["article"] != ref.article
        or x["split"] != ref.split
        or x["prefix"] != len(doc.prefix)
        or x["repeat"] != len(doc.repeat)
        or writer["prefix"] != commit(doc.prefix)
        or writer["repeat"] != commit(doc.repeat)
        or set(x["debit"]) != set(models)
        or any(
            x[k] <= 0 for k in ("diagnostic", "recording", "inspection", "peak_write", "peak_read")
        )
    ):
        raise ArithmeticError("Changed article or missing diagnostic")
    if x["seconds"] + 1e-5 < sum(
        x[k] for k in ("setup", "serve", "recording", "inspection", "diagnostic", "cold")
    ):
        raise ArithmeticError("Uncharged work")
    support(x)
    count = 96 if short else 512
    calls = verify(dict(x, short=False), roster(short), identify(ref, short), tails, count, OPTIONS)
    for k in ALIASES:
        if writer["methods"][k] != dict(writer["methods"]["full"], name=k):
            raise ArithmeticError("Additional service should pay for the same prefix")
    maximum, changed = drift(x["calls"], "native", "full")
    if (maximum, changed) != (x["max_drift"], x["disagreements"]) or maximum > 0.5 or changed:
        raise ArithmeticError("Investigate a mismatch in the original predictions")
    q = observed(x, arrays, tails)
    delta, changes = inspect(arrays, len(tails), 36, QWEN.hidden)
    full = np.asarray([r["logits"] for r in calls["full"]])
    tile = np.asarray([r["logits"] for r in calls["tile"]])
    d1, c1 = measurement(full, q.final)
    d2, c2 = measurement(tile, q.small[:, -1])
    if max(d1, d2) > 1e-7 or c1 or c2:
        raise ArithmeticError("Investigate live versus recorded projection")
    service = [verify_replay(calls[k], q, *v, x["debit"][k]) for k, v in models.items()]
    checks = dict(
        article=ref.article,
        n=len(q.length),
        gaps=maximum,
        changed=changed,
        full=d1,
        full_swaps=c1,
        small=d2,
        small_swaps=c2,
        projection=delta,
        projection_swaps=changes,
        replay_logit=max(r["logit"] for r in service),
        replay_score=max(r["score"] for r in service),
        replay_swaps=sum(r["changed"] for r in service),
        nested=x["nested"],
        fallbacks=sum(r["fallbacks"] for r in writer["methods"].values()),
    )
    if not isclose(
        sum(sum(v["seconds"] for v in r) for r in calls.values()),
        sum(r["seconds"] for r in x["calls"]),
    ):
        raise ArithmeticError("Invalid timing")
    local = stored(x)
    return calls, q, checks, service, local
