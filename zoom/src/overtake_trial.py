"""Frozen comparisons and neutral accounting for reordering after a paid answer."""

from dataclasses import replace
from time import perf_counter

import numpy as np

from .beacon import require
from .beacon_field import SIZE
from .crossing import MAIN
from .nearby import VIEWS
from .overtake import BONUS, FEES, NAMES, PRICES, PRIMARY, RULES, Policy
from .tilt import PRIMARY as PREVIOUS
from .tilt import weights
from .tilt_trial import EXPANDED
from .trail import history

PRECEDING = (PREVIOUS, "source_integral_tilt_point", "source_plain_tilt_point", MAIN)
SAME = "match_field"
MATCH = (
    *(f"match_{v}" for v in reversed(VIEWS)),
    "match_repair",
    "match_force",
    *(f"match_{r}" for r in RULES[1:]),
)
FIXED = tuple(f"nearest_{s}_{j}" for s in ("plain", "bonus") for j in range(9))
BENCH = (*EXPANDED, *FIXED)
ORDER = (*NAMES, *MATCH, *FIXED)
ALL = (*ORDER, *PRECEDING, *EXPANDED)


def plan(rows):
    out = {}
    for name, row in zip(NAMES, rows, strict=True):
        p = Policy(**{k: row[k] for k in Policy.__dataclass_fields__}).checked()
        require(
            row["name"] == name == "_".join((p.view, p.rule, p.reason, row["tag"]))
            and row["bonus"] == BONUS[p.tilt]
            and row["opening"] == FEES[p.start]
            and row["price"] == PRICES[p.step]
            and row["fallback"]
            == int(not row["met"] and row["tag"] in ("guard", "point", "tokens")),
            "Different selection",
        )
        out[name] = (p, 8 if row["fallback"] else None)
        require(not row["fallback"] or p.tilt == 0, "Fallback must score directly")
    base = next(
        out[s][0]
        for s in (PRIMARY, "field_trade_shortfall_point", "field_trade_shortfall_cap")
        if out[s][1] is None
    )
    for v in reversed(VIEWS):
        out["match_" + v] = (replace(base, view=v), None)
    out["match_repair"] = (replace(base, reason="repair"), None)
    out["match_force"] = (replace(base, start=0), None)
    for r in RULES[1:]:
        out["match_" + r] = (replace(base, rule=r), None)
    for s in ("plain", "bonus"):
        p = base if s == "bonus" else replace(base, tilt=0)
        for count in range(9):
            out[f"nearest_{s}_{count}"] = (p, count)
    require(tuple(out) == ORDER and len(set(ALL)) == len(ALL) and ALL[0] == PRIMARY, "Plan order")
    return out


def changes(reader, rule, answer):
    h = history(answer.act.trace)
    w = weights(reader.locator, rule.u, rule.v)
    rank = np.argsort(-reader.p * w, axis=1, kind="stable")
    valid = h >= 0
    shift = valid & (h != rank)
    difference = ((answer.act.mask[:, None] & (1 << rank)) > 0) != (
        np.arange(8) < valid.sum(1)[:, None]
    )
    require(
        not shift[:, 0].any() and not (difference.any(1) & ~shift.any(1)).any(),
        "Invalid initial order",
    )
    return dict(
        reordered=int(shift.any(1).sum()),
        different_set=int(difference.any(1).sum()),
        changed_steps=int(shift.sum()),
    )


def serve(panel, readers, rules, raw):
    output = {}
    logs = []
    cache = {}
    details = {}
    for key, (rule, count) in rules.items():
        reader = readers[rule.view]
        if (rule, count) in cache:
            source = cache[rule, count]
            answer = output[source]
            seconds = 0.0
            diff = details[source]
        else:
            start = perf_counter()
            answer = reader.replay(raw, rule, count)
            seconds = perf_counter() - start
            source = "run"
            cache[rule, count] = key
            diff = changes(reader, rule, answer)
        if count is not None:
            require(
                (SIZE[answer.act.mask] == count).all() and not diff["reordered"],
                "Changed fixed control",
            )
        output[key] = answer
        details[key] = diff
        logs.append(dict(**answer.summary(panel, key, seconds), obtained=source, **diff))
    require(tuple(output) == ORDER, "Missing policies")
    return output, logs
